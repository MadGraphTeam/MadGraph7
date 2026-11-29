"""The color flow of the Born of an MC@NLO event (MCatNLOColorFlow) against
get_born_flow of MadFKS, and the color-flow weights of the Born that the
Fortran provider gives as UMAMI library (color_flow_weights) against those
that MadFKS took.

MadFKS draws a leading flow c with the probability w_c / sum of the leading
w, w_c the weights of get_born_flow_weights (jamp2 of the Born), and keeps
that probability as the factor of the Born in the flow. The reference of
test_data/mcatnlo (mcatnlo_reference/make_mcatnlo_reference.py) has per point
the weights, the drawn flow and its factor: with a random number inside the
interval of that flow MCatNLOColorFlow gives the same flow and factor. The
provider test needs the aMC@NLO outputs of MADSPACE_FKS_OUTPUTS for the same
processes and masses: its weights at the Born momenta of the reference are
those of MadFKS up to a common factor (g_s = 1 there).
"""

import glob
import json
import os

import numpy as np
import pytest
from fks_testing import FKS_OUTPUTS, fks_output

import madspace as ms
from madspace.nlo.mcatnlo import born_color_flows, mcatnlo_color_flow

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


@pytest.fixture(scope="module")
def context():
    return ms.Context(device=ms.cpu_device())


def color_flow(context, leading, r, weights):
    runtime = ms.FunctionRuntime(ms.MCatNLOColorFlow(leading).function(), context)
    flow, factor = runtime(np.asarray(r, dtype=float), np.asarray(weights, dtype=float))
    return np.asarray(flow), np.asarray(factor)


def test_against_cumulative(context):
    rng = np.random.default_rng(3)
    leading = [False, True, True, False, True]
    weights = rng.random((2000, len(leading)))
    weights[::7, 2] = 0.0
    # without a positive weight of a leading flow
    weights[::11] = [1.0, 0.0, 0.0, 2.0, 0.0]
    r = rng.random(len(weights))
    flow, factor = color_flow(context, leading, r, weights)

    masked = weights * np.array(leading)
    total = masked.sum(axis=1)
    valid = total > 0
    cumulative = np.cumsum(masked, axis=1) / np.where(valid, total, 1)[:, None]
    expected = np.array(
        [np.searchsorted(c, x, side="right") for c, x in zip(cumulative, r)]
    )
    # away from the boundaries of the intervals, where rounding decides
    clear = valid & (np.abs(cumulative - r[:, None]).min(axis=1) > 1e-12)
    assert clear.sum() > 1500
    np.testing.assert_array_equal(flow[clear], expected[clear])
    picked = np.take_along_axis(masked, flow[:, None], axis=1)[:, 0]
    np.testing.assert_allclose(factor[valid], picked[valid] / total[valid], rtol=1e-15)
    # never a flow that is not leading or has no weight
    assert (np.array(leading)[flow[valid]]).all()
    assert (picked[valid] > 0).all()
    assert (factor[~valid] == 0).all()


def test_no_leading_flow():
    with pytest.raises(ValueError):
        ms.MCatNLOColorFlow([False, False])


def test_born_color_flows():
    data = {"born_color_flows": {"flows": [[[501, 0], [0, 501]]], "leading": [1]}}
    assert born_color_flows(data) == ([[[501, 0], [0, 501]]], [True])
    assert mcatnlo_color_flow(data).leading() == [True]
    with pytest.raises(ValueError):
        born_color_flows({})


def reference_points(path):
    """Per subprocess the leading flags and the points with a drawn flow:
    the weights, the drawn flow (0-based), its factor and the Born
    momenta."""
    with open(path) as f:
        data = json.load(f)
    points = {}
    for channel in data["channels"]:
        leading = [flow["leading"] for flow in channel["born_flows"]]
        entry = points.setdefault(channel["subprocess"], (leading, []))
        for point in channel["points"]:
            if point["rejected"] or point["flow"] < 1:
                continue
            flow = point["flow"] - 1
            records = [
                r
                for r in point["born_flow_weights"]
                if point["flow_factor"]
                == pytest.approx(r["weights"][flow] / r["sum"], rel=1e-14)
            ]
            assert records
            record = records[-1]
            entry[1].append(
                (record["weights"], flow, point["flow_factor"], record["p_born"])
            )
    return data["process"], points


@pytest.mark.parametrize("path", FILES, ids=os.path.basename)
def test_against_madfks(path, context):
    _, points = reference_points(path)
    for leading, entries in points.values():
        weights = np.array([e[0] for e in entries])
        flows = np.array([e[1] for e in entries])
        factors = np.array([e[2] for e in entries])
        # the middle of the interval of the drawn flow
        cumulative = np.cumsum(weights, axis=1) / weights.sum(axis=1)[:, None]
        upper = np.take_along_axis(cumulative, flows[:, None], axis=1)[:, 0]
        lower = np.where(
            flows > 0,
            np.take_along_axis(cumulative, np.maximum(flows - 1, 0)[:, None], axis=1)[
                :, 0
            ],
            0.0,
        )
        flow, factor = color_flow(context, leading, (lower + upper) / 2, weights)
        np.testing.assert_array_equal(flow, flows)
        np.testing.assert_allclose(factor, factors, rtol=1e-14)


@pytest.mark.skipif(not FKS_OUTPUTS, reason="MADSPACE_FKS_OUTPUTS names no outputs")
@pytest.mark.parametrize(
    "path",
    [f for f in FILES if f.endswith("_pythia8.json")],
    ids=os.path.basename,
)
def test_provider_weights(path, context):
    from madgraph.mg7.nlo.libraries import ALPHA_S, ProviderLibraries
    from madgraph.mg7.nlo.provider import FortranProvider

    name = os.path.basename(path)[: -len("_pythia8.json")]
    output = fks_output(OUTPUTS[name])
    _, points = reference_points(path)
    ME = ms.MatrixElement
    for subprocess, (leading, entries) in points.items():
        directory = os.path.join(output, "SubProcesses", subprocess)
        with FortranProvider(directory) as provider:
            libraries = ProviderLibraries(provider)
            api = libraries.add_to(context)["color_flows"]
            assert api.color_count() == len(leading)
            born = np.array([e[3] for e in entries])
            element = ME(
                api,
                [ME.momenta_in, ME.alpha_s_in, ME.g_ew_in],
                [ME.color_flow_weights_out],
            )
            weights = ms.FunctionRuntime(element.function(), context)(
                born, np.full(len(born), ALPHA_S), np.full(len(born), libraries.e)
            )
        weights = np.asarray(weights) * np.array(leading)
        theirs = np.array([e[0] for e in entries])
        np.testing.assert_allclose(
            weights / weights.sum(axis=1)[:, None],
            theirs / theirs.sum(axis=1)[:, None],
            rtol=0,
            atol=1e-14,
        )
