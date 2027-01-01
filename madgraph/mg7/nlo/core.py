"""The scheme-independent core of the fixed-order NLO runs of madspace on an
aMC@NLO output, which the integrands of a subtraction scheme plug into (FKS
in nlo/fks.py, Catani-Seymour in nlo/cs.py): the cards of the output, the
PDFs and alpha_s, the run through the C++ event generator of madspace and
the outputs of the run (info.json, which MadBoard reads, and the histograms
as HwU).

A run (NLORun) integrates channels. An integrand of a scheme gives the
channels of one subprocess (a P* directory of the output) and

- channel_count, channel_dimension(index) (the random numbers of a channel)
  and channel_name(index),
- choice_key, the name of the discrete choice of a channel (the FKS
  configurations) in info.json,
- channel_integrand(index, context), the C++ integrand of a channel at
  given random numbers, and generator_integrand(index, context, prefix,
  fraction, min_fraction, bins, histograms, jets, flow, discrete,
  madnis_training), a GeneratorIntegrand of madspace on it with its VEGAS
  grid, its discrete choice and its virtual trick as globals of the
  context (FKSIntegrand for FKS, CSIntegrand for CS, both with
  NLOIterationState),
- with scale_variations, the pairs of factors of mu_R and mu_F of the run
  card (scale_variations of this module), and pdf_members, the number of
  members of the PDF set of reweight_PDF (0 without), the NLO weight at each
  scale variation, then with each member, and with ew_sudakov_modes, the
  modes of the Sudakov approximation of the EW corrections (0 without), its
  weight per mode, as values of the iteration state after the NLO weight,
  its LO part and its virtual residual,
- histogram_runtime(histograms, jets), the histograms of the run, which
  the setup builds once to find out whether they fit the subprocess,
- name, incoming, beams, energy, born_pdgs, matrix_element_calls() and
  close(),
- takes_virtual and provider, for the integrands that take the virtual:
  the setup checks that the poles of the virtual of the provider cancel
  those of the subtraction terms (pole_check, as BinothLHA.f of MadFKS, with
  IRPoleCheckThreshold of FKS_params.dat) and stops where they do not,
- sample_helicity, set by the setup unless NHelForMCoverHels of
  FKS_params.dat is -1: the virtual of the generator_integrand is that of one
  helicity per point, as the MC over helicities of BinothLHA.f, for processes
  with many of them (provider_pick_helicity of fks_provider.f).

The integration follows the fixed-order run of MadFKS (driver_mintFO.f with
mint) in EventGenerator.integrate: every iteration adapts the grids, the
choice and the virtual trick of each channel to its points, which starts with
the virtual at a fifth of the points (start_virtual_fraction), not at all of them
as that of mint. After the grid
iterations the integration iterations add up their points, each iteration
with its own variance, the points of an iteration shared among the channels
by their standard deviations. Towards req_acc_FO the grid iterations start
from GRID_POINTS per dimension and double their points, and each integration
iteration has the points the errors so far imply are missing (at most four
times those before). Where req_acc_FO is -1 the run takes niters_FO
iterations of npoints_FO points per channel.

With madnis_batches, the grid iterations adapt the VEGAS grids, the
discrete choice and the virtual trick, a MadNIS training of that many
batches per subprocess turns each grid into a Flow, and the integration
iterations run with the flows (generator_integrand with flow and
madnis_training). The configurations keep the discrete choice of the state,
which goes on adapting. With madnis_discrete a DiscreteFlow with the
probabilities of the grid iterations as its prior chooses them instead. The
training integrand of FKSIntegrand has the real part times p_k and the n-body
part in equal parts over the configurations, a target that does not hold the
probabilities the flow learns (with the n-body part times p_k the flow chased
its own probabilities: e+ e- -> j j at a fixed scale after 1000 batches
5.2e-4 relative error with the DiscreteFlow and 3.9e-4 without, now 3.8e-4
with it, p p > t t~ 5.1e-3 with and without it).

The Python driver that came first (its VEGAS grids, discrete choice, virtual
trick and iterations in numpy, and the integrands at given points with the
matrix elements of the provider called from Python) lives on in the tests of
madspace as their reference (madspace/tests/nlo_reference), against which
the C++ integrands are checked point by point.
"""

import ast
import json
import logging
import math
import os
import time

import numpy as np

from madgraph.mg7.nlo import grids
from madgraph.mg7.nlo.provider import read_configurations, subprocess_directories

logger = logging.getLogger("madgraph.mg7.nlo.core")

# the cuts of NLOCuts by their names in the run card
CUTS = (
    "jetalgo",
    "jetradius",
    "ptj",
    "etaj",
    "maxjetflavor",
    "ptl",
    "etal",
    "drll",
    "drll_sf",
    "mll",
    "mll_sf",
)
# the photon cuts and recombination of the run card, numbers and switches,
# with the defaults of the NLO run card for older cards
PHOTON_CUTS = {
    "ptgmin": 20.0,
    "etagamma": -1.0,
    "r0gamma": 0.4,
    "xn": 1.0,
    "epsgamma": 1.0,
    "rphreco": 0.1,
    "etaphreco": -1.0,
}
PHOTON_SWITCHES = {
    "isoem": True,
    "gamma_is_j": True,
    "lepphreco": True,
    "quarkphreco": True,
}
# the [multiparticles] names of MG7 of particles by |pdg|, the observables
# telling no particle from its antiparticle
GROUPS = {
    5: "b",
    6: "t",
    11: "e",
    12: "ve",
    13: "mu",
    14: "vm",
    15: "ta",
    16: "vt",
    22: "a",
    23: "z",
    24: "w",
    25: "h",
}


def madspace():
    """madspace, imported where it is used, so that the module loads (and
    --help answers) without it."""
    import madspace as ms

    return ms


class Runtime:
    """A FunctionGenerator of madspace called on numpy arrays, its outputs
    by name, with its index (fks_index or layout_index) as the last argument
    where it has one. It builds its FunctionRuntime at its first call, so
    that a run that hands the function to the C++ integrands compiles it
    there only."""

    def __init__(self, function, context):
        self.function = function
        self.context = context
        self._runtime = None
        self.names = list(function.arg_types().keys())
        self.returns = list(function.return_types().keys())

    @property
    def runtime(self):
        if self._runtime is None:
            ms = madspace()
            self._runtime = ms.FunctionRuntime(self.function.function(), self.context)
        return self._runtime

    def __call__(self, *args, fks_index=None, layout_index=None):
        tensors = [np.ascontiguousarray(a) for a in args]
        for index in (fks_index, layout_index):
            if index is not None:
                tensors.append(np.ascontiguousarray(index, dtype=np.int32))
        batch = len(args[0])
        outputs = []
        for out in self.runtime.call(tensors):
            out = np.from_dlpack(out)
            outputs.append(np.full(batch, out) if out.ndim == 0 else np.array(out))
        return dict(zip(self.returns, outputs))

    def by_name(self, inputs, fks_index=None, layout_index=None):
        indices = ("fks_index", "layout_index")
        args = [inputs[name] for name in self.names if name not in indices]
        return self(*args, fks_index=fks_index, layout_index=layout_index)


# the damping exponent of the VEGAS grids, as of the classic VEGAS
VEGAS_ALPHA = 1.5

# the points per dimension of the first grid iteration of a run towards an
# accuracy, those of mint (setup_basic_mint of mint_module.f90). They take the
# virtual at START_VIRTUAL_FRACTION of them.
GRID_POINTS = 80


def born_topology(masses, nincoming, channel, order=None):
    """The Topology of the Born diagram of a channel of the provider
    (FortranProvider.channels), with the masses of the Born. With order the
    leg n of the provider is the particle order[n] of the topology, whose
    masses are then in that order (the Born of a dipole of nlo/cs.py)."""
    ms = madspace()
    order = list(range(len(masses))) if order is None else list(order)

    def line(label):
        if label < 0:
            return f"p{-label - 1}"
        position = order[label - 1]
        if position < nincoming:
            return f"i{position}"
        return f"o{position - nincoming}"

    vertices, used = [], set()
    for index, d1, d2, _, _ in channel["forest"]:
        vertices.append([line(index), line(d1), line(d2)])
        used.update([d1, d2])
    labels = list(range(1, len(masses) + 1))
    labels += [-k for k in range(1, len(channel["forest"]) + 1)]
    vertices.append([line(label) for label in labels if label not in used])
    propagators = [ms.Propagator(mass=m, width=w) for m, w in channel["props"]]
    diagram = ms.Diagram(masses[:nincoming], masses[nincoming:], propagators, vertices)
    return ms.Topology(diagram)


def real_topology(diagram, masses, nincoming):
    """The Topology of a diagram of a real emission of the aMC@NLO output
    (the diagrams of a real of real_channels_structure.json), with the masses
    of its legs. Each propagator of the diagram is (legs, pdg, s_channel,
    mass, width), legs being the external legs (from 1) on one of its sides.
    The sides not holding the first leg nest into a tree, whose vertices join
    the largest sides inside a side with the legs left over. A vertex of the
    t-channel line of a scattering (from the first to the second leg) with
    more than one other line, as of a four-gluon vertex, takes these lines
    through a massless s-channel propagator, since a Topology has t-channel
    vertices of three lines."""
    ms = madspace()
    n = len(masses)

    def line(leg):
        position = leg - 1
        if position < nincoming:
            return f"i{position}"
        return f"o{position - nincoming}"

    everything = frozenset(range(1, n + 1))
    sides, propagators = [], []
    for legs, _, _, mass, width in diagram:
        side = frozenset(legs)
        if 1 in side:
            side = everything - side
        if len(side) < 2 or len(side) > n - 2 or side in sides:
            raise ValueError(f"nlo.core: the propagators {diagram} are no tree")
        sides.append(side)
        propagators.append(ms.Propagator(mass=float(mass), width=float(width)))

    def children(side):
        # the largest sides inside side, then its legs outside them
        inner = [s for s in sides if s < side]
        largest = [s for s in inner if not any(s < t for t in inner)]
        covered = frozenset().union(*largest)
        return largest + [frozenset([leg]) for leg in sorted(side - covered)]

    def name(side):
        if len(side) == 1:
            return line(next(iter(side)))
        return f"p{sides.index(side)}"

    tree = [(side, children(side)) for side in list(sides)]
    tree.append((None, children(everything - {1})))
    vertices = []
    for parent, lines in tree:
        on_line = nincoming == 2 and (parent is None or 2 in parent)
        others = [s for s in lines if 2 not in s]
        if on_line and len(others) > 1:
            joined = frozenset().union(*others)
            sides.append(joined)
            propagators.append(ms.Propagator(mass=0.0, width=0.0))
            vertices.append([name(joined)] + [name(s) for s in others])
            lines = [s for s in lines if 2 in s] + [joined]
        head = line(1) if parent is None else name(parent)
        vertices.append([head] + [name(s) for s in lines])
    real = ms.Diagram(masses[:nincoming], masses[nincoming:], propagators, vertices)
    return ms.Topology(real)


def born_cuts(born_pdgs, run_card, nbody=False):
    """The cuts of the run card on the final-state jets, leptons and photons
    of the Born as madspace Cuts, for the bound on sqrt(s_hat) they imply:
    ptj on the jets (for two of them or more), ptl on the charged leptons,
    mll_sf on the pairs of a lepton and its antilepton and ptgmin on the photons
    where they are isolated (gamma_is_j off, cuts.f asks for as many isolated
    photons as the Born has). None without such cuts.

    With nbody those of the mappings of an n-body part without real emission,
    whose events all pass the cuts of the Born: every light parton makes a jet of
    its own, also a single one, so ptj holds for each and jetradius for the
    distance of their pairs. None for a Born with photons, which can be
    recombined with a lepton or a quark before the cuts. The bound does without
    the cut on a single jet: with it the shift of s_hat of the FKS driver is
    larger, and the error of p p > e+ e- j was too, by a fifth."""
    ms = madspace()
    observable = ms.Observable
    final = list(born_pdgs[2:])
    if nbody and 22 in final:
        return None
    items = []
    flavors = range(1, integer(run_card["maxjetflavor"]) + 1)
    light = {21, *flavors, *(-flavor for flavor in flavors)}
    jets = sorted(light.intersection(final))
    qcd = sum(pid in light for pid in final)
    if real(run_card["ptj"]) > 0 and qcd > (0 if nbody else 1):
        cut = observable(born_pdgs, observable.obs_pt, [jets])
        items.append(ms.CutItem(cut, min=real(run_card["ptj"])))
        if nbody and qcd > 1 and real(run_card["jetradius"]) > 0:
            cut = observable(born_pdgs, observable.obs_delta_r, [jets])
            items.append(ms.CutItem(cut, min=real(run_card["jetradius"])))
    leptons = [pid for pid in (11, -11, 13, -13, 15, -15) if pid in final]
    if real(run_card["ptl"]) > 0 and leptons:
        cut = observable(born_pdgs, observable.obs_pt, [leptons])
        items.append(ms.CutItem(cut, min=real(run_card["ptl"])))
    for lepton in (11, 13, 15):
        if real(run_card["mll_sf"]) > 0 and {lepton, -lepton} <= set(final):
            pair = [[lepton], [-lepton]]
            cut = observable(born_pdgs, observable.obs_pair_mass, pair)
            items.append(ms.CutItem(cut, min=real(run_card["mll_sf"])))
    ptgmin = real(run_card.get("ptgmin", PHOTON_CUTS["ptgmin"]))
    gamma_is_j = flag(run_card.get("gamma_is_j", PHOTON_SWITCHES["gamma_is_j"]))
    if ptgmin > 0 and not gamma_is_j and 22 in final:
        cut = observable(born_pdgs, observable.obs_pt, [[22]])
        items.append(ms.CutItem(cut, min=ptgmin))
    return ms.Cuts(items) if items else None


def first(value):
    """The first entry of a list of the run card (lhaid,
    dynamical_scale_choice), the value itself otherwise."""
    if isinstance(value, str) and "," in value:
        value = value.split(",")
    return value[0] if isinstance(value, (list, tuple)) else value


def entries(value):
    """The entries of a list of the run card, as a list, as the text of
    the card (separated by commas or spaces) or as a single value."""
    if isinstance(value, str):
        return value.replace(",", " ").split()
    if not isinstance(value, (list, tuple)):
        return [] if value is None else [value]
    return [entry for entry in value if str(entry).strip()]


def pdg_keys(value):
    """The PDG codes of a dictionary of the run card by PDG code
    (pt_min_pdg), as a dictionary or as the text of the card."""
    if isinstance(value, str):
        text = value.strip()
        if text in ("", "{}"):
            return []
        try:
            value = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            return [text]
    return [pdg for pdg in dict(value or {}) if pdg != "__type__"]


def scale_variations(run_card):
    """The pairs of factors of mu_R and mu_F of the scale variations of the
    run card (reweight_scale with rw_rscale and rw_fscale), in the order of
    reweight_scale of fks_singular.f (mu_F outer, mu_R inner), none without
    reweight_scale."""
    if not flag(first(run_card.get("reweight_scale", False))):
        return []

    def factors(name):
        value = run_card.get(name, "1.0")
        if isinstance(value, str):
            value = value.replace(",", " ").replace("[", " ").replace("]", " ")
            value = value.split()
        if not isinstance(value, (list, tuple)):
            value = [value]
        return [real(v) for v in value]

    return [(r, f) for f in factors("rw_fscale") for r in factors("rw_rscale")]


def pdf_reweight(run_card):
    """Whether the run card reweights with the members of the PDF set
    (reweight_PDF, of the first set of lhaid)."""
    return flag(first(run_card.get("reweight_pdf", False)))


def flag(value):
    if isinstance(value, str):
        return value.strip().lower() in ("true", ".true.", "t", "1")
    return bool(value)


def integer(value):
    return int(float(first(value)))


def real(value):
    return float(first(value))


def run_cuts(run_card):
    """The cuts of NLOCuts by their names, from the run card, with the photon
    cuts and recombination."""
    cuts = {name: real(run_card[name]) for name in CUTS}
    cuts["maxjetflavor"] = integer(cuts["maxjetflavor"])
    cuts["jetalgo"] = integer(cuts["jetalgo"])
    for name, default in PHOTON_CUTS.items():
        cuts[name] = real(run_card.get(name, default))
    for name, default in PHOTON_SWITCHES.items():
        cuts[name] = flag(run_card.get(name, default))
    return cuts


def scale_parameters(run_card):
    """The scales of the run card by the names of nlo_scale."""
    return dict(
        dynamical_scale_choice=integer(run_card["dynamical_scale_choice"]),
        fixed_ren_scale=flag(run_card["fixed_ren_scale"]),
        fixed_fac_scale=flag(run_card["fixed_fac_scale"]),
        mur_ref_fixed=real(run_card["mur_ref_fixed"]),
        muf_ref_fixed=real(run_card["muf_ref_fixed"]),
        mur_over_ref=real(run_card["mur_over_ref"]),
        muf_over_ref=real(run_card["muf_over_ref"]),
    )


def read_param_card(path):
    """The blocks of a param card (name -> key -> value, the widths under
    decay)."""
    blocks, block = {}, None
    with open(path) as f:
        for line in f:
            line = line.split("#")[0].strip()
            if not line:
                continue
            fields = line.split()
            if fields[0].lower() == "block":
                block = fields[1].lower()
                blocks[block] = {}
            elif fields[0].lower() == "decay":
                blocks.setdefault("decay", {})[fields[1]] = float(fields[2])
                block = None
            elif block:
                blocks[block][" ".join(fields[:-1])] = float(fields[-1])
    return blocks


# the largest fraction of the points of the first iteration with the virtual.
# Its approximation by the logarithms of the Born (NLOIterationState) needs few
# points, and the later iterations adapt the fraction. In MadFKS it is 1.
START_VIRTUAL_FRACTION = 0.2


def start_virtual_fraction(fks_params):
    """The fraction of the points of the first iteration that take the virtual:
    VirtualFraction of FKS_params.dat, at most START_VIRTUAL_FRACTION and at least
    MinVirtualFraction. With MinVirtualFraction 1 all points take it."""
    return max(
        min(fks_params["VirtualFraction"], START_VIRTUAL_FRACTION),
        fks_params["MinVirtualFraction"],
    )


def read_fks_params(path):
    """VirtualFraction, MinVirtualFraction, NHelForMCoverHels and
    IRPoleCheckThreshold of FKS_params.dat."""
    values = dict(VirtualFraction=1.0, MinVirtualFraction=0.005, NHelForMCoverHels=5)
    values["IRPoleCheckThreshold"] = 1e-5
    if not os.path.isfile(path):
        return values
    with open(path) as f:
        lines = [line.strip() for line in f]
    for k, line in enumerate(lines[:-1]):
        key = line.lstrip("#")
        if line.startswith("#") and key in values:
            values[key] = float(lines[k + 1].lower().replace("d", "e"))
    return values


# the points of the pole check of a subprocess, those MadFKS tries before it
# stops (nbadmax + 1 of BinothLHA.f), and the random points to find them
POLE_CHECK_POINTS = 6
POLE_CHECK_TRIES = 2000


def mapping_outputs(out, count):
    """The momenta, momentum fractions (x1, x2, broadcast to count points),
    1 - x of dressed leptons (omx1, omx2, None without) and Jacobian of the
    forward map of a PhaseSpaceMapping or CSMapping."""
    out = [np.array(np.from_dlpack(t)) for t in out]
    momenta, x1, x2, det = out[0], out[1], out[2], out[-1]
    omx = None if len(out) == 4 else (out[3], out[4])
    x1 = np.broadcast_to(x1, count).copy()
    x2 = np.broadcast_to(x2, count).copy()
    return momenta, x1, x2, omx, det


def pole_check(provider, run_card, param_card, n_f, n_l, context, threshold, seed=1):
    """The check of BinothLHA.f of MadFKS that the poles of the virtual of
    the provider cancel those of the integrated subtraction terms, here those
    of the I operator of Catani and Seymour (CSInsertion, the same poles for
    any scheme), at Born points of the first channel that pass the cuts, at
    mu = sqrt(s_hat). A point passes where for every NLO order (|dS| + |dD|)
    / (|S_avg| + |D_avg|) < threshold (S and D the single and double pole of
    the virtual and minus those of I, d their difference, avg their mean),
    as also where MadLoop flags the point (return code ending in 7), and
    points of the initialization of MadLoop (tens of the code 3 or 4) do not
    count. The check passes at the first point that passes, as in MadFKS.

    It leaves out NLO orders whose subtraction terms CSInsertion does not
    have: QED corrections with tagged photons, extra counterterms, and NLO
    orders that are no correction of a Born order, and those above max_nlo,
    which MadFKS does not compute. Returns the number of
    points it compared, 0 where it compared none (also for a negative
    threshold, which turns it off as in MadFKS).

    Raises:
        RuntimeError: where the first POLE_CHECK_POINTS points all fail.
    """
    if threshold < 0:
        return 0
    from madgraph.mg7.nlo.cs import correction_orders
    from madgraph.mg7.nlo.provider import partonic_frame

    ms = madspace()
    configurations = provider.fks_configurations
    orders = configurations["orders"]
    try:
        corrections = correction_orders(orders, ("QCD", "QED"))
    except NotImplementedError:
        return 0
    # the NLO orders MadFKS computes, up to max_nlo (keep_order_cnt): an
    # output of QCD corrections lists the QED corrections too
    top = orders.get("max_nlo")
    for group, entries in corrections.items():
        corrections[group] = [
            (
                n
                if n is not None
                and (top is None or all(a <= b for a, b in zip(orders["nlo"][n], top)))
                else None
            )
            for n in entries
        ]
    if provider.born_input_count() != len(orders["born"]):
        return 0
    groups = ["QCD"]
    if provider.tagged_factors() is None:
        groups.append("QED")
    # the NLO orders that the groups of corrections reach, without those of
    # the QED corrections with tagged photons
    left_out = {n for n in corrections["QED"] if n is not None and "QED" not in groups}
    checked = sorted(
        {n for g in groups for n in corrections[g] if n is not None} - left_out
    )
    if not checked:
        return 0
    incoming = configurations["nincoming"]
    pdgs = configurations["born_pdgs"]
    masses = [float(param_card["mass"].get(str(abs(pdg)), 0.0)) for pdg in pdgs]
    beams = (integer(run_card["lpp1"]), integer(run_card["lpp2"]))
    if incoming == 1:
        energy, leptonic = masses[0], True
    else:
        energy = 2 * math.sqrt(real(run_card["ebeam1"]) * real(run_card["ebeam2"]))
        leptonic = beams == (0, 0) or beam_kind(run_card) == "dressed"
    channel = provider.channels()[0]
    mapping = ms.PhaseSpaceMapping(
        born_topology(masses, incoming, channel), energy, leptonic=leptonic
    )
    forward = ms.FunctionRuntime(mapping.forward_function(), context)
    cuts = Runtime(
        ms.NLOCuts([pdgs], incoming=incoming, unresolved=0, **run_cuts(run_card)),
        context,
    )
    rng = np.random.default_rng(seed)
    r = rng.random((POLE_CHECK_TRIES, mapping.random_dim()))
    momenta, _, _, _, det = mapping_outputs(forward.call([r]), len(r))
    layout = np.zeros(len(momenta), dtype=np.int32)
    passes = (cuts(momenta, layout_index=layout)["mask"] != 0) & (det > 0)
    momenta = momenta[passes][: 4 * POLE_CHECK_POINTS]
    if not len(momenta):
        return 0
    cm, _ = partonic_frame(momenta, incoming)
    per_position, _, _ = provider.born(cm, np.zeros(len(cm), dtype=np.int32))
    born = provider.born_orders_of(per_position)
    keep = np.abs(born).sum(1) > 0
    cm, born = cm[keep][:POLE_CHECK_POINTS], born[keep][:POLE_CHECK_POINTS]
    if not len(cm):
        return 0
    count, b = born.shape
    total = cm[:, :incoming].sum(1)
    mu = np.sqrt(np.maximum(total[:, 0] ** 2 - (total[:, 1:] ** 2).sum(1), 0.0))
    values, codes = provider.virtual(cm, mu)
    positions = [provider.position(o) for o in orders["nlo"]]
    virtual = np.stack(
        [values["double"][:, positions], values["single"][:, positions]], -1
    )
    expected = np.zeros_like(virtual)
    options = dict(born_orders=b, n_f=n_f, incoming=incoming)
    if "QCD" in groups and any(n is not None for n in corrections["QCD"]):
        insertion = Runtime(ms.CSInsertion(pdgs, masses, **options), context)
        colors = provider.color_correlated(cm)
        alpha_s = np.full(count, 1 / (4 * math.pi))
        poles = insertion(cm, colors, alpha_s, mu)["poles"]
        for k, n in enumerate(corrections["QCD"]):
            if n is not None:
                expected[:, n] -= poles[:, k]
    if "QED" in groups and any(n is not None for n in corrections["QED"]):
        insertion = Runtime(
            ms.CSInsertion(pdgs, masses, qed=True, n_l=n_l, **options), context
        )
        _, alpha, _ = provider.couplings()
        poles = insertion(cm, born, np.full(count, alpha), mu)["poles"]
        for k, n in enumerate(corrections["QED"]):
            if n is not None:
                expected[:, n] -= poles[:, k]
    difference = np.abs(virtual - expected).sum(-1)[:, checked]
    average = np.abs((virtual + expected) / 2).sum(-1)[:, checked]
    relative = np.where(
        average > 0, difference / np.where(average > 0, average, 1), difference
    )
    flagged = codes % 10 == 7
    initialization = np.isin((codes % 100) // 10, (3, 4))
    passed = (relative < threshold).all(1) | flagged
    compared = ~initialization
    if not compared.any() or passed[compared].any():
        return int(compared.sum())
    worst = int(np.argmax(relative.max(1)))
    raise RuntimeError(
        f"nlo.core: the poles of the virtual of {provider.directory} do not "
        f"cancel those of the subtraction terms at {int(compared.sum())} points "
        f"(IRPoleCheckThreshold {threshold}): at the worst point the double "
        f"and single poles of the NLO orders {[orders['nlo'][n] for n in checked]} "
        f"are {virtual[worst][checked].tolist()} for the virtual and "
        f"{expected[worst][checked].tolist()} from the subtraction terms. "
        f"A model with resonances and EW corrections needs the complex-mass "
        f"scheme"
    )


def light_flavors(output):
    """NF and NL of coupl.inc, the light quarks and massless leptons of the
    model."""
    values = {}
    with open(os.path.join(output, "Source", "coupl.inc")) as f:
        for line in f:
            for key in ("NF", "NL"):
                head = f"PARAMETER({key}="
                if head in line.replace(" ", ""):
                    text = line.replace(" ", "").split(head)[1].split(")")[0]
                    values[key.lower()] = float(text.lower().replace("d", "e"))
    return values["nf"], values["nl"]


def read_run_card(output, values=None):
    """The run card of an aMC@NLO output by lower-case names, updated by
    values, with maxjetflavor of Source/run_card.inc where the card hides
    it and values do not set it."""
    from madgraph.various.banner import RunCardNLO

    card = RunCardNLO(os.path.join(output, "Cards", "run_card.dat"))
    run_card = {key.lower(): card[key] for key in card}
    path = os.path.join(output, "Source", "run_card.inc")
    if os.path.isfile(path):
        with open(path) as f:
            for line in f:
                if line.split("=")[0].strip().upper() == "MAXJETFLAVOR":
                    run_card["maxjetflavor"] = int(line.split("=")[1].strip())
    run_card.update({key.lower(): value for key, value in (values or {}).items()})
    return run_card


# the leptons of the beams of dressed electrons and positrons by lpp of the
# run card, the power of the sampling of their momentum fractions, get_ee_expo
# of the densities of MadFKS (pdg2pdf.f), and the alpha_s(m_Z) that pdfwrap.f
# of MadFKS sets for every set of lepton densities
DRESSED_LEPTONS = {3: 11, -3: -11}
LEPTON_POWER = 0.975
DRESSED_ALPHA_S = 0.118


def beam_kind(run_card):
    """What the beams of the run card are: "hadrons" (protons and
    antiprotons, lpp 1 and -1), "photons" (the elastic photons of protons, lpp
    2 and -2), "dressed" (electrons and positrons with the densities of
    pdlabel, lpp 3 and -3) or "leptons" (without densities, lpp 0)."""
    beam = abs(integer(run_card["lpp1"]))
    return {1: "hadrons", 2: "photons", 3: "dressed"}.get(beam, "leptons")


def incoming_count(output):
    """The number of incoming particles of the processes of an aMC@NLO
    output (ninitial of its proc_characteristics), 2 where it has none."""
    path = os.path.join(output, "SubProcesses", "proc_characteristics")
    if os.path.isfile(path):
        with open(path) as f:
            for line in f:
                key, _, value = line.partition("=")
                if key.strip() == "ninitial":
                    return int(value.strip())
    return 2


def check_run_card(run_card, incoming=2):
    """Raises NotImplementedError for the settings the driver does not
    cover, for processes of incoming particles. Settings of MadFKS that the
    driver would otherwise ignore are among them: cuts by PDG code, the
    functions of the user (custom_fcts, such as dummy_cuts), more than one
    dynamical scale choice or PDF set, beams of different energies (the lab
    frame of the cuts and histograms is the center-of-mass frame of the
    beams), another frame of the matrix elements (me_frame) and PineAPPL
    grids."""
    if integer(run_card.get("ickkw", 0)) != 0:
        raise NotImplementedError("nlo.core: no FxFx merging (ickkw)")
    for key in ("pt_min_pdg", "pt_max_pdg", "mxx_min_pdg"):
        if pdg_keys(run_card.get(key)):
            raise NotImplementedError(f"nlo.core: no cuts by PDG code ({key})")
    if entries(run_card.get("custom_fcts")):
        raise NotImplementedError(
            "nlo.core: no functions of the user (custom_fcts), the scale of "
            "the user is dynamical_scale_choice 0 or 10"
        )
    for key in ("dynamical_scale_choice", "lhaid"):
        if len(entries(run_card.get(key, []))) > 1:
            raise NotImplementedError(
                f"nlo.core: one value of {key}, not {run_card[key]}"
            )
    energies = [run_card.get(f"ebeam{k}") for k in (1, 2)]
    if incoming == 2 and None not in energies:
        if real(energies[0]) != real(energies[1]):
            raise NotImplementedError(
                f"nlo.core: beams of different energies {energies[0]} and "
                f"{energies[1]}"
            )
    from madgraph.various.banner import is_upc_label

    beams = (integer(run_card["lpp1"]), integer(run_card["lpp2"]))
    hadrons = [abs(beam) == 1 for beam in beams]
    photons = [abs(beam) == 2 for beam in beams]
    dressed = [beam in DRESSED_LEPTONS for beam in beams]
    if not (beams == (0, 0) or all(hadrons) or all(photons) or all(dressed)):
        raise NotImplementedError(f"nlo.core: beams {beams}")
    pdlabel = str(run_card["pdlabel"]).lower()
    if all(dressed) and pdlabel.startswith("emela"):
        raise NotImplementedError("nlo.core: no densities of eMELA")
    if all(photons) and is_upc_label(pdlabel):
        raise NotImplementedError("nlo.core: no photons of gamma-UPC")
    if integer(run_card.get("pdfscheme", 0)) != 0:
        raise NotImplementedError("nlo.core: only the MSbar PDF scheme")
    frame = [str(entry).strip("[] ") for entry in entries(run_card.get("me_frame"))]
    frame = [integer(entry) for entry in frame if entry] or [1, 2]
    if frame != [1, 2]:
        raise NotImplementedError(
            f"nlo.core: the matrix elements in the frame of the incoming "
            f"particles only, not me_frame {frame}"
        )
    if flag(run_card.get("pineappl", False)):
        raise NotImplementedError("nlo.core: no PineAPPL grids")


def check_dressed(directory, run_card):
    """Raises NotImplementedError for what the drivers do not cover with the
    dressed leptons of the run card, for the FKS configurations of the
    subprocess directory (its fks_configurations.json, read before the
    provider is built): incoming partons other than the leptons of the beams,
    such as their photons (which MadFKS takes with photons_from_lepton, and
    with it off gives zero as the drivers do), and emitters among the
    incoming particles (the QED corrections of their initial state)."""
    if beam_kind(run_card) != "dressed":
        return
    configurations = read_configurations(directory)
    if configurations["nincoming"] != 2:
        return
    leptons = [DRESSED_LEPTONS[integer(run_card[f"lpp{k}"])] for k in (1, 2)]
    photons = flag(run_card.get("photons_from_lepton", True))
    flavors = list(configurations["born_flavors"])
    flavors += [flavor for real in configurations["real_flavors"] for flavor in real]
    for flavor in flavors:
        for pdg, lepton in zip(flavor[:2], leptons):
            if pdg != lepton and (photons or pdg != 22):
                raise NotImplementedError(
                    f"nlo.core: dressed leptons {leptons} with an incoming {pdg}"
                )
    if any(c["j_fks"] <= 2 for c in configurations["configurations"]):
        raise NotImplementedError(
            "nlo.core: dressed leptons with emission from the initial state "
            "(QED corrections)"
        )


class DressedLeptons:
    """The densities of dressed electrons and positrons of the beams (lpp 3
    and -3), those of the set pdlabel of lep_densities in the Source
    directory source, tabulated for madspace in directory (see
    madgraph.mg7.lepton_density) and uploaded to the context, with pdgs the
    leptons of the beams. full and reduced are their luminosity sum_n
    f1_n(x1) f2_n(x2) (ee_comp_prod of pdg2pdf.f) at the scale of each beam:
    full that of the densities themselves, reduced that of the densities
    times (1 - x1)^p (1 - x2)^p of the power p = LEPTON_POWER of the sampling
    of the momentum fractions."""

    prefix = "ee"

    def __init__(self, source, directory, run_card, context):
        ms = madspace()
        from madgraph import MG5DIR
        from madgraph.mg7.lepton_density import LeptonDensity

        self.pdgs = [DRESSED_LEPTONS[integer(run_card[f"lpp{k}"])] for k in (1, 2)]
        energy = 2 * math.sqrt(real(run_card["ebeam1"]) * real(run_card["ebeam2"]))
        density = LeptonDensity(
            str(run_card["pdlabel"]).lower(),
            source,
            MG5DIR,
            ms,
            context,
            energy,
            beam_pdgs=self.pdgs,
            prefix=self.prefix,
            cache_dir=directory,
        )
        self.grid, self.meta = density.grid, density.meta
        # the ids of the components of each beam in the grid
        self.pids = [density._pids(pdg) for pdg in self.pdgs]
        self.components = density.components
        self.full = self.luminosity(0.0)
        self.reduced = self.luminosity(LEPTON_POWER)

    def offsets(self, power):
        """p - kappa0 of each component of each beam for the power p."""
        meta = self.meta
        return [
            [
                power - (kappa["c_b"] * meta["b_exp"] + kappa["c_1"])
                for kappa in (meta["kappa"][f"{n}_{pdg}"] for n in self.components)
            ]
            for pdg in self.pdgs
        ]

    def luminosity(self, power, beam_scales=True):
        """The EELuminosity of the densities times (1 - x)^power on each
        beam, with the scale of each beam or one for both."""
        offsets = self.offsets(power)
        return madspace().EELuminosity(
            self.grid,
            self.pids[0],
            self.pids[1],
            offsets[0],
            offsets[1],
            alpha_em=self.meta["alphaem"],
            lepton_mass=self.meta["me"],
            prefix=self.prefix,
            beam_scales=beam_scales,
        )


class Couplings:
    """The PdfGrid and AlphaSGrid of the run, uploaded to the context: those
    of the LHAPDF set of lhaid, or a built-in set of MadFKS (grids.BUILTIN,
    its grid or its table) with the running of alpha_s of pdfwrap.f. Lepton
    beams take alpha_s(m_Z) of the param card, dressed ones that of pdfwrap.f
    of MadFKS (DRESSED_ALPHA_S) and the densities of their leptons (leptons,
    a DressedLeptons, None for the other beams). Beams of elastic photons
    take the set of pdlabel and its alpha_s as hadrons do (setrun.f of
    MadFKS). With reweight_PDF (only for
    an LHAPDF set, as MG5aMC demands) members holds the RunningCoupling,
    the PdfGrid and the prefix of the globals of every member of its set
    (grids.lhapdf_members), pdf_set its name and error type, as
    pdf_variations of fks_cross_section takes them."""

    member_prefix = "pdf_member"

    def __init__(self, directory, run_card, param_card, context):
        ms = madspace()
        os.makedirs(directory, exist_ok=True)
        output = os.path.dirname(os.path.dirname(os.path.realpath(directory)))
        hadrons = beam_kind(run_card) == "hadrons"
        # elastic photons take the set of pdlabel for alpha_s, as hadrons do
        from_set = hadrons or beam_kind(run_card) == "photons"
        self.pdf = None
        self.members, self.pdf_set = [], None
        pdlabel = str(run_card["pdlabel"]).lower()
        reweight = hadrons and pdf_reweight(run_card)
        if reweight and pdlabel != "lhapdf":
            raise ValueError(
                "nlo.core: reweight_PDF needs the sets of LHAPDF, as in MG5aMC"
            )
        if from_set and pdlabel == "lhapdf":
            lhaid = integer(run_card["lhaid"])
            grid, info = grids.lhapdf_set(lhaid)
            self.pdf = ms.PdfGrid(grid)
            self.alpha_s = ms.AlphaSGrid(info)
            self.asmz = grids.lhapdf_alpha_s_mz(info)
        else:
            if from_set and pdlabel not in grids.BUILTIN:
                raise NotImplementedError(f"nlo.core: pdlabel {pdlabel}")
            loops = 2
            if from_set:
                self.asmz, loops = grids.BUILTIN[pdlabel]
            elif beam_kind(run_card) == "dressed":
                self.asmz = DRESSED_ALPHA_S
            else:
                self.asmz = float(param_card["sminputs"]["3"])
            path = os.path.join(directory, f"alpha_s_{self.asmz}_{loops}.info")
            grids.write_alpha_s_grid(path, self.asmz, loops)
            self.alpha_s = ms.AlphaSGrid(path)
            if hadrons:
                grid = os.path.join(directory, f"{pdlabel}_0000.dat")
                if not os.path.isfile(grid):
                    grids.write_builtin_grid(grid, pdlabel, output, directory)
                self.pdf = ms.PdfGrid(grid)
        grid_names = ("pdf_logx", "pdf_logq2", "pdf_coefficients")
        for name in (
            *grid_names,
            *(f"{DressedLeptons.prefix}.{name}" for name in grid_names),
            "alpha_s_logq2",
            "alpha_s_coefficients",
        ):
            if context.global_exists(name):
                context.delete_global(name)
        if self.pdf is not None:
            self.pdf.initialize_globals(context)
        self.alpha_s.initialize_globals(context)
        self.running = ms.RunningCoupling(self.alpha_s)
        if reweight:
            pdf_set = grids.lhapdf_members(integer(run_card["lhaid"]))
            self.pdf_set = dict(name=pdf_set["name"], error_type=pdf_set["error_type"])
            for member, (path, alpha_s) in enumerate(pdf_set["members"]):
                prefix = f"{self.member_prefix}{member}"
                for name in (*grid_names, "alpha_s_logq2", "alpha_s_coefficients"):
                    if context.global_exists(f"{prefix}.{name}"):
                        context.delete_global(f"{prefix}.{name}")
                grid, alpha_s_grid = ms.PdfGrid(path), ms.AlphaSGrid(alpha_s)
                grid.initialize_globals(context, prefix)
                alpha_s_grid.initialize_globals(context, prefix)
                self.members.append(
                    (ms.RunningCoupling(alpha_s_grid, prefix), grid, prefix)
                )
        self.leptons = None
        if beam_kind(run_card) == "dressed":
            self.leptons = DressedLeptons(
                os.path.join(output, "Source"), directory, run_card, context
            )


class Channel:
    """One channel of one subprocess, with the results of its
    ChannelEventGenerator after the run (read): its estimates from the
    NLOIterationState, its virtual fraction, the probabilities of its
    discrete choice and its histograms, nothing before."""

    def __init__(self, integrand, index):
        self.integrand, self.index = integrand, index
        self.name = integrand.channel_name(index)
        self.state = None
        self.count = 0
        self.virtual_fraction = None
        self.probabilities = []
        self.histograms = None

    def read(self, generator):
        self.state = generator.iteration_state()
        self.count = self.state.count()
        self.virtual_fraction = self.state.virtual_fraction()
        self.probabilities = list(self.state.configuration_probabilities())
        histograms = generator.histograms()
        self.histograms = None
        if histograms:
            self.histograms = []
            for histogram in histograms:
                self.histograms.append(np.asarray(histogram.bin_values))
                self.histograms.append(np.asarray(histogram.bin_errors))

    def result(self, k):
        """The estimate and its error of the k-th value of the state (NLO,
        LO, residual, then the scale variations, the PDF members and the
        modes of the Sudakov approximation)."""
        coefficients = np.zeros(k + 1)
        coefficients[k] = 1.0
        return self.combination(coefficients)

    def combination(self, coefficients):
        """The estimate and its error of a linear combination of the values
        of the state on the same points."""
        if self.count == 0:
            return 0.0, 0.0
        width = self.state.value_count()
        c = [float(v) for v in coefficients][:width]
        return tuple(self.state.combination(c))


def parse_observable(name, order_observable, multiparticles):
    """The keyword arguments of the Observable of madspace of a histogram of
    the run_card.toml of MG7 by its name, as MadgraphProcess.parse_observable
    reads it: [multiparticles] groups (with _k for the k-th hardest of a
    group by order_observable) joined by "-", then "sum" for the observable
    of the summed momenta (before the observable) or the sum of the
    observable (after it), then the observable."""
    parts = name.split("-")
    options = {"name": name, "ignore_incoming": True}
    if len(parts) == 1:
        return {**options, "observable": parts[0], "select_pids": []}
    if parts[-1] == "sum":
        options["sum_observable"] = True
        observable, selection = parts[-2], parts[:-2]
    elif parts[-2] == "sum":
        options["sum_momenta"] = True
        observable, selection = parts[-1], parts[:-2]
    else:
        observable, selection = parts[-1], parts[:-1]
    select, order = [], []
    for group in selection:
        pieces = group.split("_")
        if pieces[-1].isnumeric():
            order.append(int(pieces[-1]))
            select.append(list(multiparticles["_".join(pieces[:-1])]))
        else:
            order.append(0)
            select.append(list(multiparticles[group]))
    ordered = any(order)
    return {
        **options,
        "observable": observable,
        "select_pids": select,
        "order_observable": order_observable if ordered else None,
        "order_indices": order if ordered else [],
    }


def read_histograms(path):
    """The histograms of a TOML file in the format of the run_card.toml of
    MG7: [histograms] by name (see parse_observable) with min, max and
    bin_count, and order_by, over the groups of [multiparticles]. The
    histogram of the event weight (weight) has no meaning at fixed order and
    is left out."""
    import tomllib

    with open(path, "rb") as f:
        data = tomllib.load(f)
    entries = dict(data.get("histograms", {}))
    order = entries.pop("order_by", "pt")
    multiparticles = data.get("multiparticles", {})
    return [
        {
            "name": name,
            "min": float(entry["min"]),
            "max": float(entry["max"]),
            "bin_count": int(entry["bin_count"]),
            "observable": parse_observable(name, order, multiparticles),
        }
        for name, entry in entries.items()
        if name != "weight"
    ]


def default_histograms(configurations, energy, leptonic, decay, maxjetflavor):
    """The histograms that MG7 writes by default for the final state of the
    Born (RunCardMG7.set_default_histograms): the pt and eta of every
    final-state object, the jets (the gluon and the quarks up to
    maxjetflavor) ordered by pt, also a single one, and the other particles
    grouped by |pdg|,
    the invariant mass of every pair of them (at most ten) and sqrt_s (not
    for a decay), with the ranges of MG7 for the energy of the collision."""
    from madgraph.various.banner import RunCardMG7

    final = configurations["born_pdgs"][configurations["nincoming"] :]
    jet = [21] + [q for k in range(1, maxjetflavor + 1) for q in (k, -k)]
    groups, multiparticles = {}, {"jet": jet}
    for pdg in final:
        if pdg in jet:
            group = "jet"
        else:
            group = GROUPS.get(abs(pdg), f"pdg{abs(pdg)}")
            multiparticles[group] = [abs(pdg), -abs(pdg)]
        groups[group] = groups.get(group, 0) + 1
    slots = []
    for group, count in groups.items():
        count = min(count, RunCardMG7.max_histogram_slots)
        # jets always by their order, the real emission has one more of them
        if count == 1 and group != "jet":
            slots.append(group)
        else:
            slots += [f"{group}_{k + 1}" for k in range(count)]
    rounded = RunCardMG7._round_scale
    if decay:
        pt_max, mass_max = rounded(energy / 2, True), rounded(energy, True)
    elif leptonic:
        pt_max, mass_max = rounded(energy / 2, False), rounded(energy, True)
    else:
        pt_max, mass_max = rounded(energy / 20, False), rounded(energy / 10, True)
    bins, eta = RunCardMG7.histogram_bin_count, RunCardMG7.histogram_eta_max
    ranges = {f"{slot}-pt": (0.0, pt_max) for slot in slots}
    ranges.update({f"{slot}-eta": (-eta, eta) for slot in slots})
    pairs = [f"{a}-{b}-pair_mass" for k, a in enumerate(slots) for b in slots[k + 1 :]]
    pairs = pairs[: RunCardMG7.max_histogram_pairs]
    ranges.update({name: (0.0, mass_max) for name in pairs})
    if not decay:
        ranges["sqrt_s"] = (0.0, mass_max)
    return [
        {
            "name": name,
            "min": low,
            "max": high,
            "bin_count": bins,
            "observable": parse_observable(name, "pt", multiparticles),
        }
        for name, (low, high) in ranges.items()
    ]


class NLORun:
    """A fixed-order NLO run of madspace on an aMC@NLO output (see the
    module), with the integrands of a scheme from make_integrands, scheme
    the name of the results of the run in info.json and work_directory the
    directory in SubProcesses of the grids of the PDFs and alpha_s.

    Args:
        output: the aMC@NLO output.
        name: the name of the run, its directory in Events.
        accuracy: req_acc_FO, that of the run card by default. Zero or
            negative runs grid_iterations of grid_points and max_iterations
            of points per channel, from the run card by default (its
            npoints_FO_grid, niters_FO_grid, npoints_FO and niters_FO).
        grid_points, grid_iterations, points, max_iterations: the iterations
            of the run. Towards an accuracy the grid iterations double their
            points from grid_points on, as the first step of mint does, and
            points is the least number of points per channel of an
            iteration. By default these are GRID_POINTS per dimension of a
            channel, 4, 4000 and 50.
        seed: the seed, iseed of the run card by default, drawn where it is
            zero.
        histograms: a TOML file with the histograms (see read_histograms),
            those of default_histograms without.
        batch: the points of a batch of the event generator.
        bins: the bins per dimension of the VEGAS grids.
        run_card, param_card: values in place of those of the cards of the
            output (run_card by name, param_card as read_param_card gives
            it).
        fks_params: values in place of those of FKS_params.dat of the output
            (by the names of read_fks_params).
        run_path: the directory of info.json and the HwU file, the run in
            Events by default.
        threads: the threads of the event generator, all cores by default.
        madnis_batches: the batches of a MadNIS training per subprocess
            between the grid and the integration iterations, none by
            default.
        madnis_discrete: train a DiscreteFlow of the configurations as well
            (see the module), off by default.
    """

    scheme = None
    work_directory = "madspace_nlo"
    # the value of the states of the channels that info.json shows as the
    # cross section of the process and of the channels (see Channel.result)
    process_value = 0
    # whether the run takes the histograms of the run card or the defaults
    with_histograms = True

    def __init__(
        self,
        output,
        name="madspace_fo",
        accuracy=None,
        grid_points=None,
        grid_iterations=None,
        points=None,
        max_iterations=None,
        seed=None,
        histograms=None,
        batch=2000,
        bins=50,
        run_card=None,
        param_card=None,
        run_path=None,
        threads=-1,
        madnis_batches=0,
        madnis_discrete=False,
        fks_params=None,
    ):
        self.output = os.path.realpath(output)
        self.threads = threads
        self.madnis_batches = madnis_batches
        self.madnis_discrete = madnis_discrete
        self.run_card = read_run_card(self.output, run_card)
        check_run_card(self.run_card, incoming_count(self.output))
        self.param_card = param_card or read_param_card(
            os.path.join(self.output, "Cards", "param_card.dat")
        )
        self.fks_params = read_fks_params(
            os.path.join(self.output, "Cards", "FKS_params.dat")
        )
        self.fks_params.update(fks_params or {})
        card = self.run_card
        accuracy = real(card["req_acc_fo"]) if accuracy is None else accuracy
        self.accuracy = accuracy
        fixed_points = accuracy <= 0
        # None for GRID_POINTS per dimension of the channels, which the setup
        # knows
        self.grid_points = grid_points or (
            integer(card["npoints_fo_grid"]) if fixed_points else None
        )
        self.grid_iterations = grid_iterations or (
            integer(card["niters_fo_grid"]) if fixed_points else 4
        )
        self.points = points or (integer(card["npoints_fo"]) if fixed_points else 4000)
        self.max_iterations = max_iterations or (
            integer(card["niters_fo"]) if fixed_points else 50
        )
        self.fixed_points = fixed_points
        self.seed = integer(card.get("iseed", 0)) if seed is None else seed
        if not self.seed:
            # iseed 0 draws a seed, which info.json keeps
            self.seed = int(np.random.SeedSequence().generate_state(1)[0]) % 2**31 + 1
        self.batch, self.bins = batch, bins
        self.name = name
        self.run_path = run_path or os.path.join(self.output, "Events", name)
        os.makedirs(self.run_path, exist_ok=True)
        self.histogram_file = histograms
        self.iterations = 0
        self.start = time.time()
        self.cpu_start = time.process_time()

    def setup(self):
        ms = madspace()
        # a context of its own, so that its globals (the PDF and alpha_s
        # grids) stay out of the default context of madspace
        self.context = ms.Context(ms.cpu_device(), self.threads)
        self.couplings = Couplings(
            os.path.join(self.output, "SubProcesses", self.work_directory),
            self.run_card,
            self.param_card,
            self.context,
        )
        n_f, n_l = light_flavors(self.output)
        # setcuts.f of MadFKS raises maxjetflavor to the light flavors of the
        # model, so that a massless b is a jet
        if integer(self.run_card["maxjetflavor"]) < int(n_f):
            self.run_card["maxjetflavor"] = int(n_f)
        self.integrands = self.make_integrands(
            subprocess_directories(self.output), n_f, n_l
        )
        # the poles of the virtual against those of the subtraction terms, on
        # the integrands that take the virtual
        threshold = self.fks_params["IRPoleCheckThreshold"]
        for integrand in self.integrands:
            integrand.sample_helicity = self.fks_params["NHelForMCoverHels"] >= 0
            if getattr(integrand, "takes_virtual", False):
                points = pole_check(
                    integrand.provider,
                    self.run_card,
                    self.param_card,
                    n_f,
                    n_l,
                    self.context,
                    threshold,
                )
                logger.info("poles of %s: checked at %d points", integrand.name, points)
        self.channels = [
            Channel(integrand, k)
            for integrand in self.integrands
            for k in range(integrand.channel_count)
        ]
        if self.grid_points is None:
            self.grid_points = GRID_POINTS * max(
                channel.integrand.channel_dimension(channel.index)
                for channel in self.channels
            )
        leading = self.integrands[0]
        if not self.with_histograms:
            self.histograms = None
        elif self.histogram_file:
            self.histograms = read_histograms(self.histogram_file)
        else:
            self.histograms = default_histograms(
                dict(born_pdgs=leading.born_pdgs, nincoming=leading.incoming),
                leading.energy,
                leading.beams == (0, 0),
                leading.incoming == 1,
                integer(self.run_card["maxjetflavor"]),
            )
        if self.histograms:
            jets = self.jets()
            try:
                for integrand in self.integrands:
                    integrand.histogram_runtime(self.histograms, jets)
            except ValueError as error:
                # the real processes of QED corrections differ in more than
                # their QCD partons (a photon, a lepton pair from a photon),
                # which the default histograms do not cover
                if self.histogram_file:
                    raise
                logger.warning("no histograms: %s", error)
                self.histograms = None

    def make_integrands(self, directories, n_f, n_l):
        """The integrands of the subprocesses of the output (their P*
        directories), with the n_f light quarks and n_l massless leptons of
        the model, on self.context with self.couplings."""
        raise NotImplementedError

    def close(self):
        for integrand in getattr(self, "integrands", []):
            integrand.close()

    def total(self, k):
        coefficients = np.zeros(k + 1)
        coefficients[k] = 1.0
        return self.combination(coefficients)

    def combination(self, coefficients, subprocess=None):
        """The estimate and its error of a linear combination of the NLO
        cross section, its LO part and its virtual residual (see
        Channel.combination), summed over the channels of a subprocess (by
        the name of its P* directory) or of all. The difference NLO - k LO is
        combination([1, -k, 0])."""
        channels = [
            c
            for c in self.channels
            if subprocess is None or c.integrand.name == subprocess
        ]
        values = [c.combination(coefficients) for c in channels]
        mean = sum(v for v, _ in values)
        return mean, math.sqrt(sum(e**2 for _, e in values))

    def run(self):
        """The run through the C++ event generator of madspace: the
        GeneratorIntegrand of every channel in a ChannelEventGenerator, all of
        them integrated by EventGenerator.integrate (the grid iterations,
        then the integration iterations to the accuracy), then the outputs
        of the run, with the results the channels read from the generators.
        Returns the result."""
        ms = madspace()
        self.setup()
        try:
            self.write_status("survey")
            config = ms.GeneratorConfig()
            config.cpu_batch_size = self.batch
            # the grids adapt to the absolute weights, as those of mint
            config.vegas_damping = VEGAS_ALPHA
            config.vegas_absolute_weights = True
            jets = self.jets() if self.histograms else None
            integration = ms.IntegrationConfig()
            integration.grid_points = self.grid_points
            integration.grid_iterations = self.grid_iterations
            integration.points = self.points
            integration.max_iterations = self.max_iterations
            integration.accuracy = 0.0 if self.fixed_points else self.accuracy
            integrands, generators, event_generator = self.generators(config, jets)
            if self.madnis_batches:
                grid = ms.IntegrationConfig()
                grid.grid_points = self.grid_points
                grid.grid_iterations = self.grid_iterations
                grid.max_iterations = 0
                grid.accuracy = integration.accuracy
                event_generator.integrate(grid)
                fractions = [
                    generator.iteration_state().virtual_fraction()
                    for generator in generators
                ]
                self.write_status("madnis")
                flows = self.train_madnis(integrands, fractions)
                # other random numbers than those the flows learnt from
                integrands, generators, event_generator = self.generators(
                    config, jets, flows, fractions, self.seed + 1
                )
                integration.grid_iterations = 0
            event_generator.integrate(integration)
            for channel, generator in zip(self.channels, generators):
                channel.read(generator)
            self.iterations = (
                max(generator.status().iterations for generator in generators)
                - integration.grid_iterations
            )
            self.after_integration(config)
            self.write_status("done")
            self.warn_failed_virtuals()
            self.write_hwu()
            return self.result()
        finally:
            self.close()

    def after_integration(self, config):
        """What a scheme does after the integration with the generator
        config of the run, before the outputs: nothing by default."""

    def generators(self, config, jets, flows=None, fractions=None, seed=None):
        """The generator integrands of the channels, their ChannelEventGenerators
        and the EventGenerator of them all: with the VEGAS grids, or with the
        flows (Flow, DiscreteFlow or None) of train_madnis and the fractions of
        the virtual the grid iterations reached."""
        ms = madspace()
        integrands, generators = [], []
        for number, channel in enumerate(self.channels):
            flow, discrete = (None, None) if flows is None else flows[number]
            fraction = start_virtual_fraction(self.fks_params)
            if fractions is not None:
                fraction = fractions[number]
            integrand = channel.integrand.generator_integrand(
                channel.index,
                self.context,
                f"nlo{number}",
                fraction,
                self.fks_params["MinVirtualFraction"],
                self.bins,
                self.histograms,
                jets,
                flow,
                discrete,
            )
            integrands.append(integrand)
            generators.append(
                ms.ChannelEventGenerator(
                    contexts=[self.context],
                    integrand=integrand,
                    event_file="",
                    weight_file="",
                    config=config,
                    subprocess_index=self.integrands.index(channel.integrand),
                    name=channel.name,
                    histograms=None,
                )
            )
        event_generator = ms.EventGenerator(
            contexts=[self.context],
            channels=generators,
            seed=self.seed if seed is None else seed,
            config=config,
        )
        return integrands, generators, event_generator

    def train_madnis(self, integrands, fractions):
        """The MadNIS training of the channels after the grid iterations: per
        channel a Flow from its VEGAS grid (integrands of generators) and,
        with madnis_discrete and several FKS configurations, a DiscreteFlow
        of them conditioned on the random numbers with their probabilities as
        its prior, trained per subprocess for madnis_batches batches. Gives
        (flow, discrete) per channel."""
        ms = madspace()
        flows = []
        training = {}
        for number, (channel, integrand) in enumerate(zip(self.channels, integrands)):
            prefix = f"nlo{number}"
            vegas = integrand.adaptive_map()
            dimension = vegas.dimension()
            flow = ms.Flow(input_dim=dimension, prefix=f"{prefix}.flow")
            flow.initialize_from_vegas(self.context, vegas.grid_name(), self.seed)
            discrete = None
            count = getattr(integrand, "configuration_count", lambda: 1)()
            if self.madnis_discrete and count > 1:
                discrete = ms.DiscreteFlow(
                    option_counts=[count],
                    prefix=f"{prefix}.discrete_flow",
                    dims_with_prior=[0],
                    condition_dim=dimension,
                )
                discrete.initialize_globals(self.context, self.seed)
            flows.append((flow, discrete))
            subprocess = self.integrands.index(channel.integrand)
            training.setdefault(subprocess, []).append(
                channel.integrand.generator_integrand(
                    channel.index,
                    self.context,
                    prefix,
                    fractions[number],
                    self.fks_params["MinVirtualFraction"],
                    self.bins,
                    None,
                    None,
                    flow,
                    discrete,
                    madnis_training=True,
                )
            )
        config = ms.MadnisConfig()
        config.batches = self.madnis_batches
        config.cpu_generator_batch_size = self.batch
        optimizer_context = ms.Context(ms.cpu_device(), self.threads)
        optimizer_context.copy_globals_from(self.context)
        madnis = ms.MultiMadnisTraining(
            generator_context=self.context,
            optimizer_context=optimizer_context,
            training_args=[
                ms.TrainingArgs(config=config, integrands=items, cwnet=None)
                for _, items in sorted(training.items())
            ],
            verbosity="log",
            seed=self.seed,
        )
        madnis.train()
        return flows

    def jets(self):
        """The jet parameters of the run card for the histograms."""
        jets = {
            key: real(self.run_card[key])
            for key in ("jetalgo", "jetradius", "ptj", "etaj", "maxjetflavor")
        }
        jets["jetalgo"] = integer(jets["jetalgo"])
        jets["maxjetflavor"] = integer(jets["maxjetflavor"])
        return jets

    def channel_status(self):
        status = []
        for channel in self.channels:
            mean, error = channel.result(self.process_value)
            status.append(
                dict(
                    subprocess=self.integrands.index(channel.integrand),
                    name=channel.name,
                    mean=mean,
                    error=error,
                    count=channel.count,
                    virtual_fraction=channel.virtual_fraction,
                    **{channel.integrand.choice_key: channel.probabilities},
                )
            )
        return status

    def histogram_results(self):
        from madspace.nlo import histogram_results

        results = None
        for channel in self.channels:
            if channel.histograms is None or channel.count == 0:
                continue
            entries = histogram_results(
                self.histograms, channel.histograms, channel.count
            )
            if results is None:
                results = entries
                continue
            for total, entry in zip(results, entries):
                total["bin_values"] = [
                    a + b for a, b in zip(total["bin_values"], entry["bin_values"])
                ]
                total["bin_errors"] = [
                    math.hypot(a, b)
                    for a, b in zip(total["bin_errors"], entry["bin_errors"])
                ]
        return results or []

    def result(self):
        nlo, nlo_error = self.total(0)
        lo, lo_error = self.total(1)
        subprocesses = {}
        for integrand in self.integrands:
            entry = {}
            for key, coefficients in (("nlo", [1, 0, 0]), ("lo", [0, 1, 0])):
                sigma, error = self.combination(coefficients, integrand.name)
                entry[key] = dict(sigma=sigma, error=error)
            subprocesses[integrand.name] = entry
        result = dict(
            nlo=dict(sigma=nlo, error=nlo_error),
            lo=dict(sigma=lo, error=lo_error),
            subprocesses=subprocesses,
            unit="GeV" if self.integrands[0].incoming == 1 else "pb",
        )
        variations = getattr(self.integrands[0], "scale_variations", [])
        if variations:
            # the cross section at each pair of factors, and the envelope in
            # percent of the central one, as MG5aMC prints it
            entries = []
            for k, (ren, fact) in enumerate(variations):
                sigma, error = self.total(3 + k)
                entries.append(dict(mu_r=ren, mu_f=fact, sigma=sigma, error=error))
            values = [entry["sigma"] for entry in entries]
            up = (max(values) / nlo - 1) * 100 if nlo else 0.0
            down = (1 - min(values) / nlo) * 100 if nlo else 0.0
            result["scale_variations"] = entries
            result["scale_uncertainty"] = dict(up=up, down=down)
        members = getattr(self.integrands[0], "pdf_members", 0)
        modes = getattr(self.integrands[0], "ew_sudakov_modes", 0)
        if modes:
            # the Sudakov approximation of the EW corrections per mode (sud_mod
            # 0 and 1 of compute_ewsudakov), and the NLO with all of them, as
            # the integrand of MadFKS sums them, in total and per subprocess
            first = 3 + len(variations) + members
            with_modes = np.zeros(first + modes)
            with_modes[0] = 1.0
            with_modes[first:] = 1.0

            def estimate(coefficients, subprocess=None):
                sigma, error = self.combination(coefficients, subprocess)
                return dict(sigma=sigma, error=error)

            def per_mode(subprocess=None):
                entries = []
                for k in range(modes):
                    coefficients = np.zeros(first + modes)
                    coefficients[first + k] = 1.0
                    entries.append(dict(estimate(coefficients, subprocess), sud_mod=k))
                return entries

            result["ew_sudakov"] = per_mode()
            result["nlo_with_ew_sudakov"] = estimate(with_modes)
            for name, entry in subprocesses.items():
                entry["ew_sudakov"] = per_mode(name)
                entry["nlo_with_ew_sudakov"] = estimate(with_modes, name)
        if members:
            # the cross section with each member and the uncertainty of LHAPDF
            # in percent of its central value, as MG5aMC prints it
            first = 3 + len(variations)
            entries = []
            for k in range(members):
                sigma, error = self.total(first + k)
                entries.append(dict(member=k, sigma=sigma, error=error))
            pdf_set = self.couplings.pdf_set
            central, plus, minus = grids.pdf_uncertainty(
                [entry["sigma"] for entry in entries], pdf_set["error_type"]
            )
            result["pdf_variations"] = entries
            result["pdf_uncertainty"] = dict(
                pdf_set,
                central=central,
                up=abs(plus / central) * 100 if central else 0.0,
                down=abs(minus / central) * 100 if central else 0.0,
            )
        return result

    def matrix_element_calls(self):
        return {
            integrand.name: integrand.matrix_element_calls()
            for integrand in self.integrands
        }

    def warn_failed_virtuals(self):
        """The points whose virtual is zero, since MadLoop gave it with an
        accuracy worse than 5% or none at all (nlo/libraries.py)."""
        for name, calls in self.matrix_element_calls().items():
            virtual = calls.get("virtual", {})
            failed = virtual.get("status", {}).get("failed", 0)
            if failed:
                logger.warning(
                    "%s: the virtual failed at %d of %d points and is zero there",
                    name,
                    failed,
                    virtual["points"],
                )

    def write_status(self, status):
        nlo, error = self.total(self.process_value)
        count = sum(channel.count for channel in self.channels)
        info = dict(
            status=status,
            seed=self.seed,
            process=dict(
                name="NLO",
                subprocess=0,
                mean=nlo,
                error=error,
                count=count,
                count_unweighted=0,
                iterations=self.iterations,
                done=status == "done",
            ),
            channels=self.channel_status(),
            run_times=dict(
                wall_time_sec=time.time() - self.start,
                cpu_time_sec=time.process_time() - self.cpu_start,
            ),
            histograms=self.histogram_results(),
            **{
                self.scheme: dict(
                    result=self.result(),
                    accuracy=self.accuracy,
                    matrix_elements=self.matrix_element_calls(),
                )
            },
        )
        path = os.path.join(self.run_path, "info.json")
        with open(path + ".tmp", "w") as f:
            json.dump(info, f, indent=1)
        os.replace(path + ".tmp", path)

    def write_hwu(self):
        from madgraph.mg7.hwu_output import to_hwu

        histograms = self.histogram_results()
        if not histograms:
            return
        text = to_hwu(histograms, None, "NLO")
        if text:
            path = os.path.join(self.run_path, "MADatNLO_madspace.HwU")
            with open(path, "w") as f:
                f.write(text)
