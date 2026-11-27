# SPDX-License-Identifier: 0BSD
"""Colour sectors of closed gluon traces with no open line.

``g g > g g`` through Higgs exchanges has the colour
``tr(t^a t^b) tr(t^c t^d)`` and its two relabellings: "lines-and-traces"
sectors without open lines. Between two different pairings the metric is the
product of trace contractions, ``N^2 - 1``, against ``(N^2 - 1)^2`` on the
diagonal; every entry point of the colour algebra gives the same matrix as
the explicit contraction, including the single-factor ones that serve the
contracted full-colour plans.
"""

from __future__ import annotations

from fractions import Fraction

from pyamplicol.color.contraction import color_contraction_factor
from pyamplicol.color.contraction_factors import (
    exact_color_contraction_factor,
    exact_color_contraction_factors,
)
from pyamplicol.color.plan_build import build_color_plan
from pyamplicol.models.builtin.process_ir import build_process_ir

_PAIRINGS = [[(1, 2), (3, 4)], [(1, 3), (2, 4)], [(1, 4), (2, 3)]]


def test_traces_only_sectors_and_their_colour_matrix() -> None:
    process = build_process_ir("g g > g g", color_accuracy="full")
    plan = build_color_plan(
        process, basis="trace", color_accuracy="full", line_trace_partitions=_PAIRINGS
    )
    traced = [sector for sector in plan.sectors if sector.kind == "lines-and-traces"]
    assert [sector.closed_traces for sector in traced] == [
        tuple(pairing) for pairing in _PAIRINGS
    ]
    matrix = [
        [exact_color_contraction_factors(plan, left, right)[2] for right in traced]
        for left in traced
    ]
    assert matrix == [
        [Fraction(64) if left == right else Fraction(8) for right in range(3)]
        for left in range(3)
    ]
    for left in plan.sectors:
        for right in plan.sectors:
            exact = exact_color_contraction_factors(plan, left, right)
            for index, accuracy in enumerate(("lc", "nlc", "full")):
                assert (
                    exact_color_contraction_factor(
                        plan, left, right, accuracy=accuracy
                    )
                    == exact[index]
                )
                assert color_contraction_factor(
                    plan, left, right, accuracy=accuracy
                ) == float(exact[index])
