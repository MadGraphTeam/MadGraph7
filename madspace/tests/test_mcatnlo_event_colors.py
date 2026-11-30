"""The color connections of the S and H events of MC@NLO
(mcatnlo_event_colors of madspace.nlo.mcatnlo) against fill_icolor_H of
MadFKS.

The reference of test_data/mcatnlo (mcatnlo_reference/make_mcatnlo_reference.py)
has per point the Born flow that MadFKS drew and the colors of the H event of
every FKS configuration with weight lines (ECOLH): they are those of the
table for that flow, on one of the two sides for g > g g, which MadFKS draws
per configuration. The S event of a point takes the colors of its flow,
which the reference holds per Born flow (BFLOW).
"""

import json
from functools import cache

import pytest
from mcatnlo_testing import FILES, channel_data

from madspace.nlo.mcatnlo import mcatnlo_event_colors


@cache
def reference(path):
    with open(path) as f:
        return json.load(f)


def gluon_splitting(config):
    i, j = config["i_fks"], config["j_fks"]
    return config["real_colors"][i - 1] == 8 and config["real_colors"][j - 1] == 8


@pytest.mark.parametrize("path", FILES, ids=lambda path: path.split("/")[-1][:-5])
def test_against_madfks(path):
    seen, sides = 0, set()
    for channel in reference(path)["channels"]:
        data = channel_data(channel)
        configurations = data["configurations"]
        s_events, h_events = mcatnlo_event_colors(data)
        assert s_events == data["born_color_flows"]["flows"]
        for point in channel["points"]:
            events = [e for e in point.get("events", []) if e.get("colour_H")]
            if not events:
                continue
            flow = abs(point["flow"]) - 1
            for event in events:
                assert event["fold"] == 1
                c = event["nFKS"] - 1
                table = h_events[c][flow]
                matches = {side for side in (0, 1) if table[side] == event["colour_H"]}
                assert matches, (point["point"], event["nFKS"], table, event)
                if gluon_splitting(configurations[c]):
                    assert len(matches) == 1
                    sides |= matches
                else:
                    assert table[0] == table[1]
                seen += 1
    assert seen > 0
    # both sides drawn where there are g > g g splittings
    assert len(sides) in (0, 2)


def test_sides_and_new_line():
    """The new line of g > g g on both sides, 501 for a colorless Born, and
    the refusal of a mother the flow does not color as the splitting needs."""
    data = dict(
        nincoming=2,
        born_color_flows=dict(
            flows=[[[0, 0], [0, 0], [501, 0], [0, 501]]], leading=[True]
        ),
        configurations=[
            dict(
                i_fks=5,
                j_fks=3,
                real_colors=[1, 1, 3, -3, 8],
                splitting_type=["QCD"],
            ),
            dict(
                i_fks=5,
                j_fks=1,
                real_colors=[1, 1, 3, -3, 1],
                splitting_type=["QED"],
            ),
        ],
    )
    _, h_events = mcatnlo_event_colors(data)
    assert h_events[0][0][0] == [[0, 0], [0, 0], [502, 0], [0, 501], [501, 502]]
    assert h_events[0][0][1] == h_events[0][0][0]
    assert h_events[1][0][0] == [[0, 0], [0, 0], [501, 0], [0, 501], [0, 0]]

    gluons = dict(
        nincoming=2,
        born_color_flows=dict(
            flows=[[[0, 0], [0, 0], [501, 502], [502, 501]]], leading=[True]
        ),
        configurations=[
            dict(i_fks=5, j_fks=3, real_colors=[1, 1, 8, 8, 8], splitting_type=["QCD"])
        ],
    )
    _, h_events = mcatnlo_event_colors(gluons)
    assert h_events[0][0][1] == [[0, 0], [0, 0], [501, 503], [502, 501], [503, 502]]
    assert h_events[0][0][0] == [[0, 0], [0, 0], [503, 502], [502, 501], [501, 503]]

    gluons["born_color_flows"]["flows"] = [[[0, 0], [0, 0], [501, 0], [0, 501]]]
    with pytest.raises(ValueError, match="mother"):
        mcatnlo_event_colors(gluons)
