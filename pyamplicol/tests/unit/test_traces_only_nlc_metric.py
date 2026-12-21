# SPDX-License-Identifier: 0BSD
"""Next-to-leading colour of closed gluon traces without open lines.

With no open line, a lines-and-traces entry follows the pure-adjoint NLC
convention: its colour polynomial is truncated after ``N^(n - 2)`` for ``n``
gluons. For ``g g > g g`` the double-trace diagonal ``(N^2 - 1)^2`` gives 81
at LC, 63 at NLC and 64 at full colour, and two different pairings,
``N^2 - 1``, give 0, 9 and 8. For six gluons in three traces the diagonal
``(N^2 - 1)^3`` gives 486 at NLC, two pairings sharing one trace
``(N^2 - 1)^2`` give 81, and two pairings sharing none give 0 (full colour
512, 64 and 8). The same truncation reproduces the pure-adjoint NLC entries
of the single-trace sectors.
"""

from __future__ import annotations

from fractions import Fraction

import pytest

from pyamplicol.color.contraction_factors import (
    _line_trace_terms,
    exact_color_contraction_factors,
)
from pyamplicol.color.contraction_trace import _eval_nc_terms_exact
from pyamplicol.color.plan_build import build_color_plan
from pyamplicol.models.builtin.process_ir import build_process_ir


def _pairings(labels: tuple[int, ...]) -> list[list[tuple[int, int]]]:
    if not labels:
        return [[]]
    first, rest = labels[0], labels[1:]
    result = []
    for partner in rest:
        remaining = tuple(label for label in rest if label != partner)
        for tail in _pairings(remaining):
            result.append([(first, partner), *tail])
    return result


def _traced_matrix(process: str, pairings) -> tuple[list, list]:
    ir = build_process_ir(process, color_accuracy="full")
    plan = build_color_plan(
        ir, basis="trace", color_accuracy="full", line_trace_partitions=pairings
    )
    traced = [sector for sector in plan.sectors if sector.kind == "lines-and-traces"]
    assert [sector.closed_traces for sector in traced] == [
        tuple(pairing) for pairing in pairings
    ]
    return plan, traced


def _shared(left, right) -> int:
    return len(set(left.closed_traces) & set(right.closed_traces))


def test_four_gluon_double_traces_at_lc_nlc_and_full() -> None:
    plan, traced = _traced_matrix("g g > g g", _pairings((1, 2, 3, 4)))
    for left in traced:
        for right in traced:
            factors = exact_color_contraction_factors(plan, left, right)
            if left is right:
                assert factors == (Fraction(81), Fraction(63), Fraction(64))
            else:
                assert factors == (Fraction(0), Fraction(9), Fraction(8))


def test_six_gluon_triple_traces_at_lc_nlc_and_full() -> None:
    pairings = _pairings((1, 2, 3, 4, 5, 6))
    assert len(pairings) == 15
    plan, traced = _traced_matrix("g g > g g g g", pairings)
    expected = {
        3: (Fraction(729), Fraction(486), Fraction(512)),
        1: (Fraction(0), Fraction(81), Fraction(64)),
        0: (Fraction(0), Fraction(0), Fraction(8)),
    }
    for left in traced:
        for right in traced:
            factors = exact_color_contraction_factors(plan, left, right)
            assert factors == expected[_shared(left, right)], (
                left.closed_traces,
                right.closed_traces,
            )


_SINGLE_TRACE_CASES = [
    ("g g > g g", [[(1, 2), (3, 4)], [(1, 3), (2, 4)], [(1, 4), (2, 3)]]),
    ("g g > g g g", [[(1, 2), (3, 4, 5)], [(1, 2), (3, 5, 4)], [(3, 4), (1, 2, 5)]]),
]


@pytest.mark.parametrize(("process", "partitions"), _SINGLE_TRACE_CASES)
def test_the_truncation_reproduces_the_pure_adjoint_single_traces(
    process: str, partitions
) -> None:
    """The plan's single-trace sectors carry the pure-adjoint convention; the
    generic trace polynomial of every single-trace pair, truncated after
    ``N^n`` (LC) and ``N^(n - 2)`` (NLC), gives the same entries, so single,
    single-with-closed-traces and closed-traces pairs follow one rule."""

    ir = build_process_ir(process, color_accuracy="full")
    plan = build_color_plan(
        ir, basis="trace", color_accuracy="full", line_trace_partitions=partitions
    )
    n = len(ir.adjoint_labels)
    singles = [sector for sector in plan.sectors if sector.kind == "single-trace"]
    assert len(singles) == {4: 6, 5: 24}[n]
    for left in singles:
        for right in singles:
            terms = _line_trace_terms(left, right)
            generic = (
                _eval_nc_terms_exact(terms, min_power=n),
                _eval_nc_terms_exact(terms, min_power=n - 2),
                _eval_nc_terms_exact(terms),
            )
            assert generic == exact_color_contraction_factors(plan, left, right)
