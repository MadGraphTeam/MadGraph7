"""Helpers of the tests on the MC@NLO reference of test_data/mcatnlo
(mcatnlo_reference/make_mcatnlo_reference.py): the reference files, the
histories of their channels, the FKS configurations of the histories and the
fks_configurations.json of a channel."""

import glob
import json
import os

import numpy as np

import madspace as ms

FILES = sorted(
    glob.glob(os.path.join(os.path.dirname(__file__), "test_data", "mcatnlo", "*.json"))
)
# the outputs of MADSPACE_FKS_OUTPUTS with the processes of the reference
OUTPUTS = {
    "epem_jj": "epem_jj",
    "epem_jjj": "epem_jjj",
    "pp_epem": "pp_epem",
    "pp_ttx": "pp_ttx",
}


def process_name(path):
    """The name of the process of a reference file, a key of OUTPUTS."""
    return os.path.basename(path).rsplit("_", 1)[0]


def channel_data(channel):
    """fks_configurations.json of a channel with the Born flows of the
    reference (files written before the exporter wrote them have none)."""
    data = dict(channel["fks_configurations"])
    flows = sorted(channel["born_flows"], key=lambda flow: flow["flow"])
    data["born_color_flows"] = dict(
        flows=[flow["icolup"] for flow in flows],
        leading=[flow["leading"] for flow in flows],
    )
    return data


def masses(param_card, pdgs):
    return [param_card["mass"].get(str(abs(pdg)), 0.0) for pdg in pdgs]


def configuration(fks, history, param_card):
    """The FKSConfiguration of fks_configurations.json (its content fks) of a
    history: the configuration with its i_fks and j_fks, the PDG code of
    j_fks and the colors of the history (MCCOUP), with the masses of the
    run."""
    i, j, types = history["i_fks"], history["j_fks"], history["types"]
    for c in fks["configurations"]:
        colors = c["real_colors"]
        if (c["i_fks"], c["j_fks"]) != (i, j) or c["real_pdgs"][j - 1] != types[
            "j_pdg"
        ]:
            continue
        if (colors[i - 1], colors[j - 1]) != (types["i"], types["j"]):
            continue
        return ms.FKSConfiguration(
            i_fks=i - 1,
            j_fks=j - 1,
            pdgs=list(c["real_pdgs"]),
            colors=list(colors),
            charges=list(c["real_charges"]),
            masses=masses(param_card, c["real_pdgs"]),
            fks_j_from_i=[[k - 1 for k in js] for js in c["fks_j_from_i"]],
            splitting_types=list(c["splitting_type"]),
            incoming=fks["nincoming"],
        )
    raise AssertionError(f"no configuration of the history {i}, {j}, {types}")


def configurations(data, channel, histories):
    """The distinct FKSConfigurations of the histories of a channel and the
    index of each history among them."""
    fks = channel["fks_configurations"]
    result, keys, index = [], [], []
    for history in histories:
        c = configuration(fks, history, data["param_card"])
        key = (c.i_fks, c.j_fks, c.pdgs[c.j_fks], tuple(c.colors))
        if key not in keys:
            result.append(c)
            keys.append(key)
        index.append(keys.index(key))
    return result, index


def channel_histories(path):
    """Per channel its data and its histories."""
    with open(path) as f:
        data = json.load(f)
    for channel in data["channels"]:
        histories = [
            history
            for point in channel["points"]
            for fold in point["folds"]
            for history in fold["histories"]
        ]
        yield data, channel, histories


def mc_counterterms(context, data, channel, histories, y=None):
    """The outputs of MCatNLOCounterterm at the histories (with other values
    y of the FKS variable y) and the FKS configurations it took, with the
    momenta, the Born of get_mbar (at the g of MadFKS), the color flow and
    the shower scales of the histories."""
    fks = channel["fks_configurations"]
    param_card = data["param_card"]
    configs, index = configurations(data, channel, histories)
    flows = [flow["icolup"] for flow in channel["born_flows"]]
    params = histories[0]["gfun_params"]
    counterterm = ms.MCatNLOCounterterm(
        configs,
        flows,
        masses(param_card, fks["born_pdgs"]),
        len(histories[0]["born_weights"]),
        data["shower"].upper(),
        soft_alpha=params["alsf"],
        soft_beta=params["besf"],
        azimuthal_alpha=params["alazi"],
        azimuthal_beta=params["beazi"],
        delta_initial=params["deltaI"],
        delta_final=params["deltaO"],
    )
    # the damping range of the shower scale, the same for all dipoles of the
    # mother
    scales = []
    for history in histories:
        partner = history["partners"][0] - 1
        scales.append(
            (history["shower_scale_min"][partner], history["shower_scale_max"][partner])
        )
    scales = np.array(scales)
    runtime = ms.FunctionRuntime(counterterm.function(), context)
    outputs = runtime(
        np.array([h["p_cm"] for h in histories]),
        np.array([h["p_born"] for h in histories]),
        np.array([h["xi"] for h in histories]),
        np.array([h["y"] for h in histories]) if y is None else np.asarray(y),
        np.array(index, dtype=np.int32),
        np.array([h["born_flow"] - 1 for h in histories], dtype=np.int32),
        np.array([h["born_weights"] for h in histories]),
        np.array([h["born_spin_weights"] for h in histories]),
        scales[:, 0],
        scales[:, 1],
    )
    names = counterterm.return_types().keys()
    return dict(zip(names, (np.asarray(o) for o in outputs))), configs, index
