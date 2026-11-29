"""The pieces of MC@NLO (Frixione and Webber, arXiv:hep-ph/0204244, as MadFKS
matches it, arXiv:1405.0301) on the FKS configurations of an NLO output.

born_color_flows reads the color flows of the Born from the
fks_configurations.json of a subprocess (born_color_flows, written by
export_fks of MadGraph): per flow the color and anticolor of each Born leg
(ICOLUP of MadFKS) and whether it is leading. mcatnlo_color_flow builds the
MCatNLOColorFlow that picks the flow of an event among the leading ones with
the color-flow weights of the Born (the color_flow_weights output of a
MatrixElement), as get_born_flow of MadFKS.
"""

from .._madspace_py import MCatNLOColorFlow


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
