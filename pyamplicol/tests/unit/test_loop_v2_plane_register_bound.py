# SPDX-License-Identifier: 0BSD
"""Loop plane applications of programs whose call arguments are large.

SymJIT folds an intermediate read once into the expression tree of its
reader and splits an assignment's tree at its scratch registers (five
complex ones on x86-64), but not the argument tree of a call through memory
(a scalar primitive, or ``log`` and ``sqrt`` through the plane's cut
canonicalisation): such a tree needing more registers was refused ("the
expression is too large (not enough scratch registers)"). The QCD+QED
parameter program of a five-point request with a final-state photon at NLC
(its N_c-graded counterterms) takes ``real_part`` of sums needing seven. The
plane compiler then holds every call operand in memory
(``symjit_plane::compile_inlined_program_bounded``): the same arithmetic, so
the plane equals the evaluator.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pyamplicol import _rusticol
from pyamplicol._internal.physics.symbols import symbols
from pyamplicol.loops.scalar_frontend import _producer_predicate

pytestmark = pytest.mark.loop_fast

# Inputs of the program: a balanced sum of 23 products of distinct inputs
# (nothing to factor) needs six registers.
WIDTH = 48


def _primitive(name: str) -> Any:
    return symbols.qualified(
        f"pyamplicol_scalar_v1::{name}", eval={"complex": _producer_predicate(name)}
    )


def _large_arguments() -> tuple[Any, int]:
    """``log``, ``sqrt`` and the scalar primitive ``real_part`` of distinct
    sums of 23 products each (no product shared between them, so each sum is
    read once, by its call), and an output not calling anything."""
    from symbolica import Expression, S

    x = [S(f"symjit_register_bound_x{i}") for i in range(WIDTH)]

    def chain(step: int) -> Any:
        return sum(
            (x[2 * i] * x[(2 * i + step) % WIDTH] for i in range(23)),
            Expression.num(0),
        )

    outputs = [
        chain(1).log(),
        chain(3).sqrt() * x[0],
        _primitive("real_part")(chain(5)) + x[1],
        chain(7) * x[2],
    ]
    evaluator = Expression.evaluator_multiple(
        outputs, x, jit_compile=False, n_cores=1
    )
    return evaluator, len(outputs)


def test_large_call_arguments_compile_and_equal_the_evaluator() -> None:
    from pyamplicol.loops.native import load_loop_native

    evaluator, outputs = _large_arguments()
    rng = np.random.default_rng(7)
    real = rng.uniform(0.5, 1.5, size=(3, WIDTH))
    complex_rows = real + 1j * rng.uniform(-0.5, 0.5, size=(3, WIDTH))
    rows = np.concatenate([real.astype(np.complex128), complex_rows])
    # log and sqrt read cut functions: the plane check certifies their
    # real-axis side at the real rows.
    application, inputs, count = load_loop_native().compile_v2_plane(
        bytes(evaluator.save()), 2, False, real.tolist()
    )
    assert (inputs, count) == (WIDTH, outputs)
    expected = np.asarray(evaluator.evaluate_complex(rows), dtype=np.complex128)
    assert np.isfinite(expected).all()
    flat = _rusticol._evaluate_symjit_plane_application_v2(
        bytes(application), WIDTH, outputs, rows.view(np.float64).ravel().tolist(), len(rows)
    )
    values = np.asarray(flat, dtype=np.float64).view(np.complex128).reshape(-1, outputs)
    assert np.allclose(values, expected, rtol=1e-12, atol=0.0), (values, expected)
    # Deterministic: a second compilation saves the same bytes.
    again, _, _ = load_loop_native().compile_v2_plane(
        bytes(evaluator.save()), 2, False, real.tolist()
    )
    assert bytes(again) == bytes(application)
