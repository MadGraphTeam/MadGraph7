# SPDX-License-Identifier: 0BSD
"""The branch guards of the lowered counterterms (refusal
``counterterm-parameter-branch``).

The counterterm lowering resolves each UFO ``cond`` and ``reglog`` of a
counterterm coefficient once (``ct_recursion.CoefficientLowering``): a
condition that depends on adjustable model parameters is taken on its
nonzero side and recorded, per rule, as an assumption (an expression in the
model's parameters that must not vanish, ``CountertermModel.assumptions``).
The model's counterterms differ between a zero and a nonzero value of such
an expression (the massless counterterm of a quark is not the massless
limit of the massive one: logarithms of the mass against poles), so the
lowered counterterms hold only while it stays nonzero.

Each base of each assumption the request's counterterm program reads
(``CountertermModel.request_assumptions``) is a guard (``bases``):

* at generation, the guards that do not read the renormalisation scale are
  decided on the card in use, right after the counterterm program is
  lowered (``ct_closure.check_request_assumptions``); a guard that breaks
  is refused, naming the expression, the values and the remedies;
* the native export stores every guard with the parameter program
  (``native_trees._parameter_program``), as an exact evaluator built like
  the program's own outputs (the scalar front end's expressions and helper
  functions, the program's inputs, the scale as the point's ``mu_R²``), and
  the native core decides it at every binding and at every evaluation, in
  the Python runtime, the C API and the SDK alike
  (``rusticol_core::loop_v2::trees::guards``): exactly where it is a
  rational function of the inputs as given, else at the evaluation's
  precision with its error (the difference to a higher precision, both from
  the exact inputs); a binding that breaks one is refused, and so is a point
  (it fails alone, the other points are served).

The refusal's text is the native core's (``counterterm_branch_message``), one
text for every entry point.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

#: The listed refusal (``refusals.LOOP_ADMISSION_REFUSALS``).
REFUSAL_KEY = "counterterm-parameter-branch"

#: A broken guard: its expression, the external parameter it is (or None),
#: the values it reads (name, text) and its decision ("zero", "singular" or
#: "undecided").
Broken = tuple[str, "str | None", Sequence[tuple[str, str]], str]


def bases(expression: Any) -> list[Any]:
    """The bases of an assumption (a product of factors that must not
    vanish, each possibly to a power): every factor's base, without the
    numbers, in order."""

    from symbolica import AtomType

    kind = expression.get_type()
    factors = list(expression) if kind == AtomType.Mul else [expression]
    found = []
    for factor in factors:
        base = next(iter(factor)) if factor.get_type() == AtomType.Pow else factor
        if base.get_type() != AtomType.Num:
            found.append(base)
    return found


def display(expression: Any) -> str:
    """An expression in the model's parameters as the refusal names it (the
    parameters' short names)."""

    return str(expression)


def value_text(value: complex) -> str:
    """A card value as the refusal shows it (the native core shows a
    binding's exact decimal)."""

    if value.imag:
        return repr(value)
    real = float(value.real)
    return str(int(real)) if real.is_integer() else repr(real)


def message(model: str | None, where: str, broken: Sequence[Broken]) -> str:
    """The refusal's message (the native core's words) of ``where`` against
    the broken guards ``broken``."""

    from pyamplicol.loops.native import load_loop_native

    return str(
        load_loop_native().counterterm_branch_message(
            model or "",
            where,
            [
                (expression, parameter, [tuple(item) for item in values], decision)
                for expression, parameter, values, decision in broken
            ],
        )
    )


def refusal(broken: Sequence[Broken], where: str, *, model: str | None = None) -> Any:
    """The typed refusal (``counterterm-parameter-branch``) of ``where`` (a
    card, a binding: a singular phrase) against the broken guards
    ``broken``: a ``LoopRequestUnsupported`` that is also a ``ValueError``
    (the callers' type), whose text is the native runtimes' for the same
    guards."""

    from .refusals import LoopRequestUnsupportedValue

    return LoopRequestUnsupportedValue(REFUSAL_KEY, message(model, where, broken))


def from_native(text: str) -> Any:
    """The typed refusal of a native refusal's text (a runtime's,
    ``CountertermBranchError``): its message between the key and the rule,
    which the listed refusal's text adds again word for word (the native
    rule and remedy are the table's, ``test_loop_v2_counterterm_assumptions``),
    so ``str()`` is the native text."""

    from .refusals import LoopRequestUnsupportedValue

    head = f"{REFUSAL_KEY}: "
    body = text[len(head) :] if text.startswith(head) else text
    body = body.split(". Rule: ", 1)[0]
    return LoopRequestUnsupportedValue(REFUSAL_KEY, body)


def parameters_of(expressions: Iterable[Any]) -> list[str]:
    """The model parameters (short names) the expressions read, sorted."""

    return sorted(
        {
            symbol.get_name().rsplit("::", 1)[-1]
            for expression in expressions
            for symbol in expression.get_all_symbols(False)
            if "::" in symbol.get_name()
        }
    )


__all__ = [
    "REFUSAL_KEY",
    "Broken",
    "bases",
    "display",
    "from_native",
    "message",
    "parameters_of",
    "refusal",
    "value_text",
]
