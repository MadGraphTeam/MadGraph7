"""The MC@NLO reference of MadFKS (test_data/mcatnlo, written by
mcatnlo_reference/make_mcatnlo_reference.py), checked for what the MC
counterterms of madspace take from it.

Every channel has its points, its FKS configurations and the Born colour
flows. Each history of the MC subtraction belongs to an FKS configuration of
the channel, with i_fks and j_fks of that configuration and the FKS mother as
the emitter of the shower. Its MC term per connection and split-order
position, times xi^2 (1 - y) and the no-emission probability, is the term of
the subtraction, which adds the weights of the types 12 (S event) and 13
(H event) of the weight lines of the point.
"""

import glob
import json
import os

import pytest

FILES = sorted(
    glob.glob(os.path.join(os.path.dirname(__file__), "test_data", "mcatnlo", "*.json"))
)


@pytest.fixture(scope="module", params=FILES, ids=os.path.basename)
def reference(request):
    with open(request.param) as f:
        return json.load(f)


def histories(point):
    return [h for fold in point["folds"] for h in fold["histories"]]


def test_files():
    names = {os.path.basename(f) for f in FILES}
    for process in ("epem_jj", "pp_epem", "pp_ttx"):
        for shower in ("pythia8", "herwig7"):
            # MadFKS has no Herwig7 kernel for a massive outgoing emitter
            if (process, shower) != ("pp_ttx", "herwig7"):
                assert f"{process}_{shower}.json" in names


def test_channels(reference):
    shower = reference["shower"].upper()
    assert reference["run_card"]["parton_shower"] == shower
    assert reference["channels"]
    for channel in reference["channels"]:
        assert channel["shower"] == shower
        assert not channel["mcatnlo_delta"]
        configurations = channel["fks_configurations"]["configurations"]
        assert len(configurations) == channel["fks_integrated"]
        assert channel["fks_configs"] >= channel["fks_integrated"]
        assert channel["mc_masses"]["21"] == 0
        assert len(channel["orders"]) == channel["amp_split_size"]
        assert channel["points"]
        flows = channel["born_flows"]
        assert [flow["flow"] for flow in flows] == list(range(1, len(flows) + 1))
        assert any(flow["leading"] for flow in flows)
        for flow in flows:
            assert len(flow["icolup"]) == channel["nexternal"] - 1


def test_histories(reference):
    for channel in reference["channels"]:
        configurations = channel["fks_configurations"]["configurations"]
        for point in channel["points"]:
            for history in histories(point):
                conf = configurations[history["nFKSprocess"] - 1]
                assert (history["i_fks"], history["j_fks"]) == (
                    conf["i_fks"],
                    conf["j_fks"],
                )
                assert history["k_fks"] == history["i_fks"]
                assert history["l_fks"] == history["j_fks"]
                assert history["n_connect"] == len(history["connections"]) or (
                    # a second connection to the same partner is not evaluated
                    history["n_connect"] == 2
                    and len(history["connections"]) == 1
                )
                assert 1 <= history["born_flow"] <= len(channel["born_flows"])
                n = channel["nexternal"]
                assert len(history["p_cm"]) == n
                assert len(history["p_born"]) == n - 1


def test_subtraction_weights(reference):
    """The MC term of each subtraction and the weights of the types 12 and
    13 it added."""
    count = 0
    for channel in reference["channels"]:
        for point in channel["points"]:
            # add_wgt drops zero weights (no MC term or a zero no-emission
            # probability)
            subtractions = [
                (h, s)
                for h in histories(point)
                for s in h["subtractions"]
                if s["wgt_S"] != 0 or s["wgt_H"] != 0
            ]
            lines = {
                t: [c for c in point["contributions"] if c["type"] == t]
                for t in (12, 13)
            }
            assert len(lines[12]) == len(lines[13]) == len(subtractions)
            for (history, s), line_S, line_H in zip(subtractions, *lines.values()):
                term = history["xmcxsec"][s["connection"] - 1][s["iamp"] - 1]
                factor = history["xi"] ** 2 * (1 - history["y"]) * history["probne"]
                assert s["xmcxsec"] == pytest.approx(term * factor, rel=1e-14)
                assert line_S["nFKS"] == line_H["nFKS"] == history["nFKSprocess"]
                assert not line_S["H_event"] and line_H["H_event"]
                assert line_S["wgt"][0] == pytest.approx(s["wgt_S"], rel=1e-14)
                assert line_H["wgt"][0] == pytest.approx(s["wgt_H"], rel=1e-14)
                count += 1
    assert count > 0


def test_born_flows(reference):
    """The sampled Born colour flow is a leading one, drawn with the weight
    of get_born_flow_weights."""
    for channel in reference["channels"]:
        leading = [flow["leading"] for flow in channel["born_flows"]]
        for point in channel["points"]:
            if point["rejected"]:
                continue
            records = point["born_flow_weights"]
            for record in records:
                weights = record["weights"]
                assert len(weights) == len(leading)
                assert all(w == 0 for w, lead in zip(weights, leading) if not lead)
                assert record["sum"] == pytest.approx(sum(weights), rel=1e-14)
            flow = point["flow"]
            if flow < 1:
                # no flow where the Born fails the cuts, then only H events
                assert all(line["H_event"] for line in point["contributions"])
                continue
            assert leading[flow - 1]
            assert any(
                point["flow_factor"]
                == pytest.approx(r["weights"][flow - 1] / r["sum"], rel=1e-14)
                for r in records
            )


def test_events(reference):
    """Every weight line has the shower scales of its event, an H line also
    the colours of the H event."""
    for channel in reference["channels"]:
        n = channel["nexternal"]
        for point in channel["points"]:
            events = {(e["nFKS"], e["fold"]): e for e in point.get("events", [])}
            for line in point["contributions"]:
                event = events[(line["nFKS"], line["fold"])]
                if line["H_event"]:
                    assert len(event["colour_H"]) == n
                    assert event["emsca_H"][0][0] > 0
                else:
                    assert event["emsca_S"][0][0] > 0
