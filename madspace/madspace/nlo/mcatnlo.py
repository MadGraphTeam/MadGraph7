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
compute_MCsubtraction_kl of MadFKS.
"""

from .._madspace_py import (
    MCatNLOBorn,
    MCatNLOColorFlow,
    MCatNLOCounterterm,
    MCatNLOSpinVector,
)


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
