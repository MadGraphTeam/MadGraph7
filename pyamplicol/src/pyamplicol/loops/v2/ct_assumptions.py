# SPDX-License-Identifier: 0BSD
"""The parameter assumptions of the lowered counterterms, at generation and
at every runtime binding.

The counterterm lowering resolves each UFO ``cond`` and ``reglog`` of a
counterterm coefficient once (``ct_recursion.CoefficientLowering``): a
condition that depends on an adjustable model parameter is taken on the side
of its nonzero value and recorded as an assumption, an expression in the
model's parameters that must not vanish (``CountertermModel.assumptions``).
The model's counterterms differ between a zero and a nonzero value of such a
parameter (the massless counterterm of a quark is not the massless limit of
the massive one: logarithms of the mass against poles), so the lowered
counterterms hold only while it stays nonzero. A card or a binding that sets
it to zero is refused (``counterterm-parameter-branch``) with the parameters
named and the two remedies: fix it to zero at generation, where the lowering
takes the zero side, or give it a nonzero value.

The check runs where the parameters are known:

* at generation, on the card in use, right after the lowering
  (``ct_recursion.lower_model_counterterms``);
* in the Python counterterm path at every point's parameters
  (``CountertermModel.check_parameters``);
* in the Python runtime of a stored process at every binding
  (``loops.v2.artifact``): the assumptions are stored with the process
  (its assembly record's ``counterterm_assumptions``) as expression trees in
  the external parameters (``assumption_tree``), which ``tree_decision``
  evaluates without Symbolica.
"""

from __future__ import annotations

import cmath
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

#: The listed refusal (``refusals.LOOP_ADMISSION_REFUSALS``).
REFUSAL_KEY = "counterterm-parameter-branch"

# The functions an assumption tree may call, evaluated in binary64.
_FUNCTIONS = {
    "log": cmath.log,
    "exp": cmath.exp,
    "sqrt": cmath.sqrt,
    "sin": cmath.sin,
    "cos": cmath.cos,
    "tan": cmath.tan,
    "abs": lambda z: complex(abs(z)),
    "conj": lambda z: z.conjugate(),
}


def refusal(
    names: Sequence[str],
    where: str,
    *,
    model: str | None = None,
    other: Sequence[tuple[str, str]] = (),
) -> Any:
    """The typed refusal of ``where`` (a card, a binding: a singular phrase)
    against the lowered counterterms' assumptions: the parameters ``names``
    it sets to zero, and ``other`` (assumption, decision) it breaks without
    a zero parameter. A ``LoopRequestUnsupported`` that is also a
    ``ValueError`` (the callers' type)."""

    from .refusals import LoopRequestUnsupportedValue

    names = list(names)
    of_model = f" of the model {model!r}" if model else ""
    parts = []
    if names:
        plural = len(names) > 1
        shown = " and ".join(names)
        zeros = " and ".join(f"{name} = 0" for name in names)
        fixed = ", ".join(f'{name} = "0"' for name in names)
        them, they, value = (
            ("them", "they cannot", "nonzero values")
            if plural
            else ("it", "it cannot", "a nonzero value")
        )
        parts.append(
            f"the counterterms{of_model} were lowered with {shown} nonzero (the "
            f"nonzero branch of a UFO cond or reglog of {them}), but {where} sets "
            f"{zeros}: the model's counterterms differ between a zero and a "
            "nonzero value (the massless counterterm is not the massless limit "
            f"of the massive one), so {they} cross zero after generation; fix "
            f"{them} to zero at generation, [loop.preparation] fixed_parameters "
            f"= {{ {fixed} }}, or give {them} {value}"
        )
    words = {"zero": "vanish", "singular": "singular", "undecided": "undecidable"}
    for assumption, decision in other:
        parts.append(
            f"the counterterms{of_model} were lowered assuming {assumption} "
            f"nonzero, and {where} makes it {words.get(decision, decision)}"
        )
    return LoopRequestUnsupportedValue(REFUSAL_KEY, "; ".join(parts))


def assumption_tree(expression: Any) -> Any:
    """``expression`` (a Symbolica expression in external parameters) as a
    JSON tree that ``tree_value`` evaluates: ``["num", re, im]``,
    ``["sym", name]`` (the parameter's short name), ``["add", [...]]``,
    ``["mul", [...]]``, ``["pow", base, exponent]``, ``["fn", name,
    [...]]``; None where it calls a function outside ``_FUNCTIONS``."""

    from symbolica import AtomType, Expression

    kind = expression.get_type()
    if kind == AtomType.Num:
        value = complex(expression)
        return ["num", value.real, value.imag]
    if kind == AtomType.Var:
        if expression == Expression.PI:
            return ["num", math.pi, 0.0]
        if expression == Expression.E:
            return ["num", math.e, 0.0]
        if expression == Expression.I:
            return ["num", 0.0, 1.0]
        return ["sym", expression.get_name().rsplit("::", 1)[-1]]
    children = [assumption_tree(child) for child in expression]
    if any(child is None for child in children):
        return None
    if kind in (AtomType.Add, AtomType.Mul):
        # Symbolica orders the terms of a sum and the factors of a product
        # by the symbols' creation order, which differs between processes:
        # sorted, the stored tree is one text for one expression.
        children.sort(key=lambda child: json.dumps(child, sort_keys=True))
        return ["add" if kind == AtomType.Add else "mul", children]
    if kind == AtomType.Pow:
        return ["pow", children[0], children[1]]
    name = expression.get_name().rsplit("::", 1)[-1]
    if name not in _FUNCTIONS:
        return None
    return ["fn", name, children]


def tree_symbols(tree: Any) -> set[str]:
    """The parameter names a tree reads."""

    if tree[0] == "sym":
        return {tree[1]}
    if tree[0] == "num":
        return set()
    if tree[0] == "pow":
        return tree_symbols(tree[1]) | tree_symbols(tree[2])
    children = tree[2] if tree[0] == "fn" else tree[1]
    found: set[str] = set()
    for child in children:
        found |= tree_symbols(child)
    return found


def tree_value(tree: Any, values: Mapping[str, complex]) -> complex:
    """A tree's value at ``values`` (binary64; ``KeyError`` for a parameter
    without a value, ``ZeroDivisionError`` or a non-finite result where it
    is singular)."""

    head = tree[0]
    if head == "num":
        return complex(tree[1], tree[2])
    if head == "sym":
        return complex(values[tree[1]])
    if head == "add":
        return sum((tree_value(child, values) for child in tree[1]), 0j)
    if head == "mul":
        out = 1 + 0j
        for child in tree[1]:
            out *= tree_value(child, values)
        return out
    if head == "pow":
        base = tree_value(tree[1], values)
        exponent = tree_value(tree[2], values)
        if exponent.imag == 0 and exponent.real == int(exponent.real):
            n = int(exponent.real)
            if base == 0 and n < 0:
                raise ZeroDivisionError("a vanishing base to a negative power")
            return complex(base**n)
        return complex(base**exponent)
    if head == "fn":
        return complex(_FUNCTIONS[tree[1]](*(tree_value(c, values) for c in tree[2])))
    raise ValueError(f"unknown assumption tree node {head!r}")


def tree_decision(tree: Any, values: Mapping[str, complex]) -> str:
    """``"non-zero"``, ``"zero"`` or ``"singular"`` for a tree at ``values``
    (``"undecided"`` where a parameter has no value)."""

    try:
        value = tree_value(tree, values)
    except KeyError:
        return "undecided"
    except (ZeroDivisionError, OverflowError, ValueError):
        return "singular"
    if not (math.isfinite(value.real) and math.isfinite(value.imag)):
        return "singular"
    return "zero" if value == 0 else "non-zero"


def violations(
    records: Iterable[Mapping[str, Any]], values: Mapping[str, complex]
) -> list[str]:
    """The parameters a binding sets to zero against stored assumptions
    (``records``: the assembly record's ``counterterm_assumptions``, each
    ``{"expression": text, "tree": tree or None, "parameters": names}``):
    for every assumption that ``values`` makes vanish or singular (or that
    cannot be evaluated), its parameters that are zero there, or all of
    them when none is; sorted, without repetition."""

    found: set[str] = set()
    for record in records:
        parameters = [str(name) for name in record.get("parameters", ())]
        tree = record.get("tree")
        decision = "undecided" if tree is None else tree_decision(tree, values)
        if decision == "non-zero":
            continue
        zeros = [name for name in parameters if values.get(name) == 0]
        if tree is None and not zeros:
            continue
        found.update(zeros or parameters)
    return sorted(found)


__all__ = [
    "REFUSAL_KEY",
    "assumption_tree",
    "refusal",
    "tree_decision",
    "tree_symbols",
    "tree_value",
    "violations",
]
