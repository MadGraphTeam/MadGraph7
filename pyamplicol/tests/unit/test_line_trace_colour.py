# SPDX-License-Identifier: 0BSD
"""Colour sectors with closed gluon traces beside open lines.

``g g > t t~`` through ``g g -> H* -> t t~`` has the colour
``delta_ij tr(t^a t^b)``: an open line without gluons times a closed trace of
the two gluons. The planner adds such ``"lines-and-traces"`` sectors only for
the groupings it is given; their colour matrix with the open-line sectors is
the SU(3) one (colour-flow normalisation, ``tr(t^a t^b) = delta^ab``).
"""

from __future__ import annotations

from fractions import Fraction

from pyamplicol.color.contraction_factors import exact_color_contraction_factors
from pyamplicol.color.plan_build import build_color_plan
from pyamplicol.models.builtin.process_ir import build_process_ir


def test_plans_without_groupings_are_unchanged() -> None:
    process = build_process_ir("g g > t t~", color_accuracy="full")
    plain = build_color_plan(process, color_accuracy="full")
    assert [sector.kind for sector in plain.sectors] == ["open-lines", "open-lines"]
    assert all("closed_traces" not in sector.to_json_dict() for sector in plain.sectors)


def test_line_trace_sector_and_its_colour_matrix() -> None:
    process = build_process_ir("g g > t t~", color_accuracy="full")
    plan = build_color_plan(
        process, color_accuracy="full", line_trace_partitions=[[(1, 2)]]
    )
    kinds = [sector.kind for sector in plan.sectors]
    assert kinds == ["open-lines", "open-lines", "lines-and-traces"]
    traced = plan.sectors[2]
    assert traced.closed_traces == ((1, 2),)
    assert traced.color_words == ((3, 4), (1, 2))
    assert traced.to_json_dict()["closed_traces"] == [[1, 2]]
    matrix = [
        [
            exact_color_contraction_factors(plan, left, right)[2]
            for right in plan.sectors
        ]
        for left in plan.sectors
    ]
    # Explicit SU(3) tensors give the same matrix.
    assert matrix == [
        [Fraction(64, 3), Fraction(-8, 3), Fraction(8)],
        [Fraction(-8, 3), Fraction(64, 3), Fraction(8)],
        [Fraction(8), Fraction(8), Fraction(24)],
    ]
    # Leading colour keeps the diagonal: a closed trace of two gluons beside an
    # open line is as leading as the two gluons on the line.
    lc = [
        [
            exact_color_contraction_factors(plan, left, right)[0]
            for right in plan.sectors
        ]
        for left in plan.sectors
    ]
    assert [lc[index][index] for index in range(3)] == [27, 27, 27]
    assert lc[0][2] == lc[2][0] == 0
