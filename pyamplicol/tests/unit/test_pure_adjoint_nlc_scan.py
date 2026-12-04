# SPDX-License-Identifier: 0BSD
"""The NLC entries of pure-gluon single traces against their definition.

NLC keeps the colour polynomial of a pair of traces down to ``N_c^(n - 2)``.
For every pair of cyclic words of two to six gluons, the colour algebra's
NLC entry (and its LC and full-colour entries) equals the exact trace
polynomial truncated accordingly; the two orientations of a three-gluon trace
give ``-2 N_c`` (their polynomial is ``-2 N_c + 2 / N_c``), not ``-N_c``.
"""

from __future__ import annotations

import math
from fractions import Fraction

import pytest

from pyamplicol.color.contraction_factors import (
    _line_trace_terms,
    exact_color_contraction_factors,
)
from pyamplicol.color.contraction_trace import _eval_nc_terms_exact
from pyamplicol.color.plan_build import build_color_plan
from pyamplicol.models.builtin.process_ir import build_process_ir


@pytest.mark.parametrize("gluons", [2, 3, 4, 5, 6])
def test_every_pure_adjoint_entry_is_its_truncated_polynomial(gluons: int) -> None:
    process = "g g > " + " ".join(["g"] * (gluons - 2)) if gluons > 2 else "g g > h"
    ir = build_process_ir(process, color_accuracy="nlc")
    plan = build_color_plan(
        ir, basis="trace", color_accuracy="nlc", fold_trace_reflections=False
    )
    n = len(ir.adjoint_labels)
    assert n == gluons
    singles = [sector for sector in plan.sectors if sector.kind == "single-trace"]
    assert len(singles) == max(1, math.factorial(gluons - 1))
    for left in singles:
        for right in singles:
            terms = _line_trace_terms(left, right)
            expected = (
                _eval_nc_terms_exact(terms, min_power=n),
                _eval_nc_terms_exact(terms, min_power=n - 2),
                _eval_nc_terms_exact(terms),
            )
            assert exact_color_contraction_factors(plan, left, right) == expected, (
                left.color_words,
                right.color_words,
            )


def test_the_two_orientations_of_three_gluons_at_nlc() -> None:
    ir = build_process_ir("g g > g", color_accuracy="nlc")
    plan = build_color_plan(
        ir, basis="trace", color_accuracy="nlc", fold_trace_reflections=False
    )
    first, second = (s for s in plan.sectors if s.kind == "single-trace")
    assert exact_color_contraction_factors(plan, first, second)[1] == Fraction(-6)
