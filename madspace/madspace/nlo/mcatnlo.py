"""The pieces of MC@NLO (Frixione and Webber, arXiv:hep-ph/0204244, as MadFKS
matches it, arXiv:1405.0301) on the FKS configurations of an NLO output.

born_color_flows reads the color flows of the Born from the
fks_configurations.json of a subprocess (born_color_flows, written by
iolibs/fks_configurations.py of MadGraph): per flow the color and anticolor of
each Born leg (ICOLUP of MadFKS) and whether it is leading. mcatnlo_color_flow builds the
MCatNLOColorFlow that picks the flow of an event among the leading ones with
the color-flow weights of the Born (the color_flow_weights output of a
MatrixElement), as get_born_flow of MadFKS. mcatnlo_spin_vector and
mcatnlo_born build the spin vector of the azimuthal part of the Born of the
MC counterterms (MCatNLOSpinVector) and that Born per NLO order
(MCatNLOBorn), as get_mbar of MadFKS, and mcatnlo_counterterm the
MCatNLOCounterterm of the MC counterterms of the FKS configurations, as
compute_MCsubtraction_kl of MadFKS. mcatnlo_shower_scale builds the
MCatNLOShowerScale of the shower scales of the S events from the Born
configurations of a process, as compute_shower_scale_nbody of MadFKS, and
mcatnlo_subtraction the MCatNLOSubtraction that splits the real emission,
the FKS counterterms and the MC counterterms of a history into its S and H
parts, as compute_native_NLOPS_weights of MadFKS. mcatnlo_luminosity gives
the luminosity of every flavor that MCatNLOChannelIntegrand takes, with the
tables of the flavors of the S and H events. mcatnlo_event_colors gives the
color connections of the S and H events for every Born flow, as
fill_icolor_S and fill_icolor_H of MadFKS, and mcatnlo_h_event_scale the
MCatNLOHEventScale of the shower scales of the H events. For MC@NLO-Delta
(Frederix, Frixione, Prestel and Torrielli, arXiv:2002.12716) read_sudakov
reads the Sudakov tables of pysudakov of MadFKS (MCatNLOSudakov) and
mcatnlo_delta builds the MCatNLODelta of its no-emission probability and the
starting scales of the lines of the S and H events, as compute_delta of
MadFKS. For the masses of the shower in the events, read_mc_masses reads
MCmasses_<shower>.inc of an output and mcatnlo_shower_masses gives the masses
of an event on the shell of the shower as put_on_MC_mshell of MadFKS.
"""

import re

from .._madspace_py import (
    MCatNLOBorn,
    MCatNLOColorFlow,
    MCatNLOCounterterm,
    MCatNLODelta,
    MCatNLOHEventScale,
    MCatNLOShowerScale,
    MCatNLOSpinVector,
    MCatNLOSubtraction,
    MCatNLOSudakov,
)

# the colors of get_color of MadFKS for the SM by the absolute PDG code, 1
# for the others
SM_COLORS = {**{q: 3 for q in range(1, 7)}, 21: 8}


def born_color_flows(data):
    """The color flows of the Born of fks_configurations.json (its parsed
    content data): flows, per flow the [color, anticolor] of each Born leg,
    and leading, whether each flow is leading.

    Raises ValueError for an output written before the file had the flows."""
    flows = data.get("born_color_flows")
    if flows is None:
        raise ValueError(
            "fks_configurations.json has no born_color_flows, which MC@NLO needs: "
            "write the output again with this MadGraph"
        )
    if len(flows["flows"]) != len(flows["leading"]):
        raise ValueError("born_color_flows: one leading flag per flow expected")
    return flows["flows"], [bool(leading) for leading in flows["leading"]]


def mcatnlo_color_flow(data):
    """The MCatNLOColorFlow of the Born of fks_configurations.json (its
    parsed content data)."""
    return MCatNLOColorFlow(born_color_flows(data)[1])


def mcatnlo_spin_vector(born, data):
    """The MCatNLOSpinVector of the FKS configurations of
    fks_configurations.json (its parsed content data), in their order, with
    the Born mapping born for the masses (see fks_configurations of
    madspace.nlo.fks)."""
    from .fks import fks_configurations

    return MCatNLOSpinVector(fks_configurations(born, data))


def mcatnlo_born(born, data):
    """The MCatNLOBorn of the FKS configurations of fks_configurations.json
    (its parsed content data), in their order, with the Born mapping born for
    the masses and the coupling orders of the file."""
    from .fks import fks_configurations, fks_coupling_orders

    return MCatNLOBorn(fks_configurations(born, data), fks_coupling_orders(data))


def mcatnlo_subtraction(born, data, **options):
    """The MCatNLOSubtraction of the FKS configurations of
    fks_configurations.json (its parsed content data), in their order, with
    the Born mapping born for the masses and the coupling orders of the file.
    options: h_damp_one and h_damp_power of fks_powers.inc, and delta for
    the probability of MC@NLO-Delta, see MCatNLOSubtraction."""
    from .fks import fks_configurations, fks_coupling_orders

    return MCatNLOSubtraction(
        fks_configurations(born, data), fks_coupling_orders(data), **options
    )


def mcatnlo_counterterm(born, data, shower, **g_functions):
    """The MCatNLOCounterterm of the FKS configurations of fks_configurations.json
    (its parsed content data), in their order (that of fks_index).

    Args:
        born: the PhaseSpaceMapping of the Born process, for its masses (see
            fks_configurations of madspace.nlo.fks).
        data: the content of fks_configurations.json.
        shower: the parton_shower of the run card, "PYTHIA8" or "HERWIG7".
        g_functions: the parameters of the G functions and the deltas of
            MCatNLOCounterterm (soft_alpha, soft_beta, azimuthal_alpha,
            azimuthal_beta, delta_initial, delta_final), the defaults those of
            MadFKS.
    """
    from .fks import fks_configurations

    flows, _ = born_color_flows(data)
    return MCatNLOCounterterm(
        fks_configurations(born, data),
        flows,
        list(born.external_masses()),
        len(data["orders"]["nlo"]),
        shower,
        **g_functions,
    )


def mcatnlo_h_event_scale(born, data, shower, shower_scale_factor, collider_energy):
    """The MCatNLOHEventScale of the FKS configurations of
    fks_configurations.json (its parsed content data), in their order, with
    the colors of their H events of mcatnlo_event_colors.

    Args:
        born: the PhaseSpaceMapping of the Born process, for its masses (see
            fks_configurations of madspace.nlo.fks).
        data: the content of fks_configurations.json.
        shower: the parton_shower of the run card, "PYTHIA8" or "HERWIG7".
        shower_scale_factor: that of the run card.
        collider_energy: the sum of the beam energies.
    """
    from .fks import fks_configurations

    flows, events = mcatnlo_event_colors(data)
    colors = [
        [
            [[color for leg in side for color in leg] for side in flow]
            for flow in per_flow
        ]
        for per_flow in events
    ]
    return MCatNLOHEventScale(
        fks_configurations(born, data),
        colors,
        flows,
        list(born.external_masses()),
        shower,
        shower_scale_factor,
        collider_energy,
    )


def mcatnlo_shower_scale(
    pdgs,
    channels,
    masses,
    lepton_collider,
    collider_energy,
    colors=None,
    **options,
):
    """The MCatNLOShowerScale of a Born process.

    Args:
        pdgs: the PDG codes of the Born, the two incoming first.
        channels: the Born configurations in the order of the channels, as
            born_conf.inc of MadFKS has them (channels of FortranProvider of
            madgraph.mg7.nlo.provider): per configuration a dict with its
            forest, per propagator [propagator, daughter 1, daughter 2,
            sprop, tprid], and props, per propagator [mass, width].
        masses: the masses by the PDG code (int or str, its absolute value,
            as the mass block of the param card), the absent ones massless.
        lepton_collider: whether neither beam has a parton density.
        collider_energy: the sum of the beam energies.
        colors: the colors by the absolute PDG code, those of the SM by
            default (SM_COLORS, 1 for the particles outside it).
        options: shower_scale_factor, max_jet_flavor and bw_cutoff of
            MCatNLOShowerScale.
    """
    forests = [[list(entry[1:5]) for entry in c["forest"]] for c in channels]
    propagators = [[list(prop) for prop in c["props"]] for c in channels]
    masses = {abs(int(pdg)): float(mass) for pdg, mass in masses.items()}
    used = {abs(pdg) for pdg in pdgs}
    for forest in forests:
        used.update(abs(entry[k]) for entry in forest for k in (2, 3))
    if colors is None:
        colors = {pdg: SM_COLORS.get(pdg, 1) for pdg in used}
    else:
        colors = {abs(int(pdg)): int(color) for pdg, color in colors.items()}
    return MCatNLOShowerScale(
        list(pdgs),
        forests,
        propagators,
        masses,
        colors,
        lepton_collider,
        collider_energy,
        **options,
    )


def mcatnlo_luminosity(data, pdf_grid=None, pdf_grid2=None, beams=(1, 1)):
    """The luminosity of MCatNLOChannelIntegrand for the FKS configurations of
    fks_configurations.json (its parsed content data), with the tables of its
    flavors: one NLOLuminosity of every flavor at once (all_groups, a group
    per flavor of the Born or of a real matrix element, the Born first), per
    configuration the groups of its real flavors, the groups of the flavors
    of the Born and per configuration the flavor of the Born under each of
    its real flavors (fks_born_flavor_indices of madspace.nlo.fks), the
    flavors of its S events.

    Args:
        data: the content of fks_configurations.json.
        pdf_grid, pdf_grid2, beams: those of nlo_luminosity.

    Returns:
        luminosity, real_flavors, born_flavors, real_born_flavors.

    Raises:
        ValueError: as nlo_luminosity and fks_born_flavor_indices.
    """
    from . import nlo_luminosity
    from .fks import fks_born_flavor_indices

    groups, positions = [], {}

    def group(flavor):
        key = tuple(flavor)
        if key not in positions:
            positions[key] = len(groups)
            groups.append([list(flavor)])
        return positions[key]

    born_flavors = [group(flavor) for flavor in data["born_flavors"]]
    real_flavors = [
        [group(flavor) for flavor in data["real_flavors"][c["real_me"] - 1]]
        for c in data["configurations"]
    ]
    luminosity = nlo_luminosity(
        groups,
        beams=beams,
        pdf_grid=pdf_grid,
        pdf_grid2=pdf_grid2,
        nincoming=int(data.get("nincoming", 2)),
        sum_flavors=True,
        all_groups=True,
    )
    return luminosity, real_flavors, born_flavors, fks_born_flavor_indices(data)


def mcatnlo_event_colors(data):
    """The color connections of the S and H events of the FKS configurations
    of fks_configurations.json (its parsed content data), as fill_icolor_S
    and fill_icolor_H of MadFKS.

    The S event of a point takes the [color, anticolor] of each Born leg of
    its Born flow. The H event of FKS configuration c takes them on the
    legs of its real process, i_fks inserted, and gives i_fks and j_fks the
    colors of the splitting of the Born leg j_fks with one new color line,
    the largest of the flow plus one (501 for a colorless Born). For
    g > g g the new line goes to one side or the other with equal
    probability, which MadFKS draws per FKS configuration: side 1 where its
    random number is above 1/2, side 0 otherwise. The splittings of the photon
    (QED splitting type) keep the colors of the mother or open a new line
    for a photon splitting into quarks.

    Returns:
        (S, H), S[f] the colors of the Born legs in flow f and H[c][f][side]
        those of the legs of the real process of configuration c, each a list
        of [color, anticolor] per leg.

    Raises:
        ValueError: as born_color_flows, for a splitting that MadFKS has no
            colors for, or for a flow that does not color the mother as the
            splitting needs.
    """
    flows = [[list(leg) for leg in flow] for flow in born_color_flows(data)[0]]
    incoming = int(data.get("nincoming", 2))
    real_events = []
    for config in data["configurations"]:
        i_fks, j_fks = config["i_fks"], config["j_fks"]
        if i_fks <= j_fks:
            raise ValueError("mcatnlo_event_colors: i_fks after j_fks expected")
        if len(set(config["splitting_type"])) > 1:
            raise ValueError(
                "mcatnlo_event_colors: no colors for a splitting of both QCD and QED"
            )
        qed = config["splitting_type"][0] == "QED"
        i_part = config["real_colors"][i_fks - 1]
        j_part = config["real_colors"][j_fks - 1]
        per_flow = []
        for flow in flows:
            lc = max(max(leg) for leg in flow) or 500
            mother = flow[j_fks - 1]
            per_flow.append(
                [
                    _h_event_colors(
                        flow,
                        i_fks,
                        j_fks,
                        i_part,
                        j_part,
                        mother,
                        lc,
                        qed,
                        j_fks <= incoming,
                        side,
                    )
                    for side in (0, 1)
                ]
            )
        real_events.append(per_flow)
    return flows, real_events


def _h_event_colors(flow, i_fks, j_fks, i_part, j_part, mother, lc, qed, initial, side):
    """The colors of the legs of an H event, fill_icolor_H of MadFKS with
    its random number above 1/2 for side 1."""
    real = [list(leg) for leg in flow[: i_fks - 1]] + [[0, 0]]
    real += [list(leg) for leg in flow[i_fks - 1 :]]
    c, a = mother
    new = lc + 1

    def need(condition):
        if not condition:
            raise ValueError(
                f"mcatnlo_event_colors: the Born flow gives the mother {mother}, "
                f"which the splitting of {j_part} into {i_part} cannot take"
            )

    if not initial:
        if (j_part, i_part) == (3, -3):  # g/a > q q~
            if qed:
                colors = [0, new], [new, 0]
            else:
                need(c and a)
                colors = [0, a], [c, 0]
        elif (j_part, i_part) == (-3, 3):  # g/a > q~ q
            if qed:
                colors = [new, 0], [0, new]
            else:
                need(c and a)
                colors = [c, 0], [0, a]
        elif (j_part, i_part) == (3, 8):  # q > q g
            need(c and not a)
            colors = [c, new], [new, 0]
        elif (j_part, i_part) == (-3, 8):  # q~ > q~ g
            need(a and not c)
            colors = [new, a], [0, new]
        elif (j_part, i_part) == (3, 1):  # q > q a
            colors = [0, 0], [c, 0]
        elif (j_part, i_part) == (-3, 1):  # q~ > q~ a
            colors = [0, 0], [0, a]
        elif (j_part, i_part) == (1, 3):  # q > a q
            colors = [c, 0], [0, 0]
        elif (j_part, i_part) == (1, -3):  # q~ > a q~
            colors = [0, a], [0, 0]
        elif (j_part, i_part) == (8, 8):  # g > g g
            need(c and a)
            colors = ([new, a], [c, new]) if side else ([c, new], [new, a])
        elif (j_part, i_part) == (1, 1):
            colors = [0, 0], [0, 0]
        else:
            raise ValueError(
                f"mcatnlo_event_colors: no colors for the final-state splitting "
                f"of {j_part} into {i_part}"
            )
    else:
        if (j_part, i_part) == (-3, -3):  # g/a > q q~, q~ incoming
            if qed:
                colors = [0, new], [0, new]
            else:
                need(c and a)
                colors = [0, c], [0, a]
        elif (j_part, i_part) == (3, 3):  # g/a > q~ q, q incoming
            if qed:
                colors = [new, 0], [new, 0]
            else:
                need(c and a)
                colors = [a, 0], [c, 0]
        elif (j_part, i_part) == (3, 8):  # q > q g
            need(c and not a)
            colors = [new, c], [new, 0]
        elif (j_part, i_part) == (-3, 8):  # q~ > q~ g
            need(a and not c)
            colors = [a, new], [0, new]
        elif (j_part, i_part) == (8, 3):  # q > g q
            need(a and not c)
            colors = [new, 0], [new, a]
        elif (j_part, i_part) == (8, -3):  # q~ > g q~
            need(c and not a)
            colors = [0, new], [c, new]
        elif (j_part, i_part) == (3, 1):  # q > q a
            colors = [0, 0], [c, 0]
        elif (j_part, i_part) == (-3, 1):  # q~ > q~ a
            colors = [0, 0], [0, a]
        elif (j_part, i_part) == (1, 3):  # q > a q
            colors = [a, 0], [0, 0]
        elif (j_part, i_part) == (1, -3):  # q~ > a q~
            colors = [0, c], [0, 0]
        elif (j_part, i_part) == (1, 1):
            colors = [0, 0], [0, 0]
        elif (j_part, i_part) == (8, 8):  # g > g g
            need(c and a)
            colors = ([new, c], [new, a]) if side else ([a, new], [c, new])
        else:
            raise ValueError(
                f"mcatnlo_event_colors: no colors for the initial-state splitting "
                f"of {j_part} into {i_part}"
            )
    real[i_fks - 1], real[j_fks - 1] = list(colors[0]), list(colors[1])
    return real


# the flavors of the tables of pysudakov by PDG code, in the order of
# MCatNLOSudakov
SUDAKOV_FLAVORS = (1, 2, 3, 4, 5, 6, 21)
SUDAKOV_TYPES = 4


def _fortran_numbers(text):
    return [
        float(v.lower().replace("d", "e")) for v in re.findall(r"[-+.\dDdEe]+", text)
    ]


def read_sudakov(path):
    """The MCatNLOSudakov of the Sudakov tables of MC@NLO-Delta in a Fortran
    source of pysudakov (vendor/SudGen/sudakov.f of MadGraph, SubProcesses/
    sudakov.f of an aMC@NLO output): per function pysudakov_<flavor>_<type>
    its knots (stv, xmv) and its table (gridv), interpolated in the scale and
    the mass themselves (stmap and xmmap the identity).

    Raises:
        ValueError: for a table that is missing, knots that differ between
            the tables, or other maps.
    """
    with open(path) as f:
        text = f.read()
    for name, var in (("stmap", "st"), ("xmmap", "xm")):
        body = re.search(rf"function {name}\(\w+\)(.*?)\n\s+end", text, re.S | re.I)
        code = [
            line.strip().lower()
            for line in (body.group(1).splitlines() if body else [])
            if line.strip() and not line[:1].lower() == "c"
        ]
        if not body or f"tmp={var}" not in code:
            raise ValueError(
                f"read_sudakov: {path} has a {name} that is not the identity"
            )
    starts = list(re.finditer(r"function pysudakov_(\d+)_(\d+)\(st,xm\)", text))
    tables, knots = {}, None
    for k, start in enumerate(starts):
        end = starts[k + 1].start() if k + 1 < len(starts) else len(text)
        block = text[start.end() : end]
        data = {}
        for match in re.finditer(
            r"data\s+(stv|xmv|\(gridv\(inst,\s*(\d+)\),inst=1,\s*\d+\))\s*/(.*?)/",
            block,
            re.S,
        ):
            name = match.group(1) if match.group(2) is None else int(match.group(2))
            data[name] = _fortran_numbers(match.group(3).replace("#", " "))
        scales, masses = data.get("stv"), data.get("xmv")
        if not scales or not masses:
            raise ValueError(f"read_sudakov: {start.group(0)} has no knots")
        if knots is None:
            knots = (scales, masses)
        elif (scales, masses) != knots:
            raise ValueError("read_sudakov: the tables have different knots")
        rows = [data.get(m + 1) for m in range(len(masses))]
        if any(row is None or len(row) != len(scales) for row in rows):
            raise ValueError(f"read_sudakov: {start.group(0)} has an incomplete table")
        tables[(int(start.group(1)), int(start.group(2)))] = [
            v for row in rows for v in row
        ]
    values = []
    for sudakov_type in range(1, SUDAKOV_TYPES + 1):
        for flavor in SUDAKOV_FLAVORS:
            if (flavor, sudakov_type) not in tables:
                raise ValueError(
                    f"read_sudakov: {path} has no table of {flavor} and type {sudakov_type}"
                )
            values += tables[(flavor, sudakov_type)]
    return MCatNLOSudakov(knots[0], knots[1], values)


def mcatnlo_delta(
    born,
    data,
    sudakov,
    pdf_grid=None,
    pdf_grid2=None,
    beams=(1, 1),
    **options,
):
    """The MCatNLODelta of the FKS configurations of fks_configurations.json
    (its parsed content data), in their order, with the colors of their H
    events of mcatnlo_event_colors.

    Args:
        born: the PhaseSpaceMapping of the Born process, for its masses (see
            fks_configurations of madspace.nlo.fks).
        data: the content of fks_configurations.json.
        sudakov: the MCatNLOSudakov of the run (read_sudakov).
        pdf_grid, pdf_grid2: the PdfGrid of the hadron beams, None for
            lepton beams.
        beams: lpp1 and lpp2 of the run card, 1 for protons, -1 for
            antiprotons (whose PDFs take the charge conjugated partons) and 0
            for leptons without densities.
        options: charm_mass, bottom_mass, max_jet_flavor,
            shower_scale_factor and collider_energy of MCatNLODelta.
    """
    from . import beam_flavors
    from .fks import fks_configurations

    flows, events = mcatnlo_event_colors(data)
    colors = [
        [
            [[color for leg in side for color in leg] for side in flow]
            for flow in per_flow
        ]
        for per_flow in events
    ]
    pairs = beam_flavors(data["born_flavors"], beams)
    return MCatNLODelta(
        fks_configurations(born, data),
        colors,
        flows,
        list(born.external_masses()),
        list(data["born_pdgs"]),
        [[pair[beam] for pair in pairs] for beam in (0, 1)],
        sudakov,
        pdf_grid,
        pdf_grid2=pdf_grid2,
        densities=[abs(int(beam)) == 1 for beam in beams],
        **options,
    )


def read_mc_masses(path):
    """The masses of the shower of MCmasses_<shower>.inc of an aMC@NLO output
    (SubProcesses), the mcmass of fill_MC_mshell of MadFKS, as {PDG code:
    mass} for the absolute PDG codes."""
    masses = {}
    with open(path) as f:
        for line in f:
            found = re.match(r"\s*mcmass\((\d+)\)\s*=\s*(\S+)", line)
            if found:
                masses[int(found.group(1))] = _fortran_numbers(found.group(2))[0]
    return masses


def mcatnlo_shower_masses(pdgs, masses, mc_masses, incoming=2, i_fks=None, j_fks=None):
    """The masses of an event of MC@NLO on the shell of the shower, as
    put_on_MC_mshell of add_write_info.f of MadFKS gives them.

    Gluons, quarks up to the bottom and leptons that are massless in MadGraph
    take the mass of the shower, the other particles keep theirs. In an H
    event i takes the mass xmi of the shower of its flavor and j its own xmj
    (that of MadGraph for a heavy quark, zero for a photon). The masses of
    the generation (emass of MadFKS) are those, with massless incoming
    partons, a massless i and xmi + xmj for a final-state j (zero for an
    incoming one).

    Args:
        pdgs: the PDG codes of the event, the Born for an S event.
        masses: the masses of MadGraph of its particles.
        mc_masses: the masses of the shower by the absolute PDG code
            (read_mc_masses).
        incoming: the number of incoming particles.
        i_fks, j_fks: the positions (from 0) of i and j of an H event, None
            for an S event.

    Returns:
        (generation, written): the masses of the generation and those the
        event file takes (xmcmass of MadFKS, before getxmss_madfks lowers
        an incoming one).
    """

    def shower_mass(pdg, mass):
        code = abs(int(pdg))
        if mass == 0.0 and (code == 21 or 1 <= code <= 5 or 11 <= code <= 16):
            return mc_masses.get(code, 0.0)
        return mass

    written = [shower_mass(pdg, mass) for pdg, mass in zip(pdgs, masses)]
    generation = [0.0 if k < incoming else mass for k, mass in enumerate(written)]
    if i_fks is not None:
        code_i, code_j = abs(int(pdgs[i_fks])), abs(int(pdgs[j_fks]))
        xmi = mc_masses.get(code_i, 0.0)
        if code_j in (1, 2, 3, 21) or (code_j in (4, 5) and masses[j_fks] == 0.0):
            xmj = mc_masses.get(code_j, 0.0)
        elif code_j == 22:
            xmj = 0.0
        else:
            xmj = masses[j_fks]
        written[i_fks], written[j_fks] = xmi, xmj
        generation[i_fks] = 0.0
        generation[j_fks] = xmi + xmj if j_fks >= incoming else 0.0
    return generation, written
