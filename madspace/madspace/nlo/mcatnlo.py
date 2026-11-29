"""The pieces of MC@NLO (Frixione and Webber, arXiv:hep-ph/0204244, as MadFKS
matches it, arXiv:1405.0301) on the FKS configurations of an NLO output.

born_color_flows reads the color flows of the Born from the
fks_configurations.json of a subprocess (born_color_flows, written by
export_fks of MadGraph): per flow the color and anticolor of each Born leg
(ICOLUP of MadFKS) and whether it is leading. mcatnlo_color_flow builds the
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
tables of the flavors of the S and H events.
"""

from .._madspace_py import (
    MCatNLOBorn,
    MCatNLOColorFlow,
    MCatNLOCounterterm,
    MCatNLOShowerScale,
    MCatNLOSpinVector,
    MCatNLOSubtraction,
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


def mcatnlo_subtraction(born, data, **h_damp):
    """The MCatNLOSubtraction of the FKS configurations of
    fks_configurations.json (its parsed content data), in their order, with
    the Born mapping born for the masses and the coupling orders of the file.
    h_damp: h_damp_one and h_damp_power of fks_powers.inc, see
    MCatNLOSubtraction."""
    from .fks import fks_configurations, fks_coupling_orders

    return MCatNLOSubtraction(
        fks_configurations(born, data), fks_coupling_orders(data), **h_damp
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
