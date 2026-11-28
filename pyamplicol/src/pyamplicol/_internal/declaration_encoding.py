# SPDX-License-Identifier: 0BSD
"""A version-independent canonical encoding of UFO declarations.

The sheet certificate of a loop model (``loops.shipped_profiles``) hashes its
declarations as the scalar front end executes them, so every string of a record
is read as the Python expression it parses to. ``ast.dump`` is not a stable
serialisation of that tree: its output changed between supported CPython
versions (3.13 stopped printing empty fields such as ``keywords=[]``). This
module writes its own encoding instead, walking the parsed tree with a fixed
schema:

* every node is a list ``[kind, field, ...]`` with its kind's fields in the
  order of ``_SCHEMA`` (list fields always present, empty or not; ``ctx``,
  ``type_comment``, ``kind`` and source positions never);
* operators are their fixed names (``_OPERATORS``);
* constants are tagged by type with an exact text: ``int`` in decimal, ``float``
  by ``float.hex``, ``complex`` by the hex of both parts, ``str`` as is, ``bool``
  and ``None`` by name;
* a node kind outside the schema raises ``UnknownSyntax`` (the caller reads the
  model as written), never a fallback to ``ast.dump``;
* a string that is no Python expression is ``["text", string]``.

The schema covers every node kind of the recorded electroweak loop models and
of loop_sm. Checked on CPython 3.11, 3.12, 3.13 and 3.14
(``CHECKED_PYTHON_VERSIONS``; ``tests/unit/test_declaration_encoding.py``,
which CI runs on each of them).

Stdlib only: the lightweight compatibility job imports it without the
package's native or symbolic dependencies.
"""

from __future__ import annotations

import ast
import hashlib
import json
import warnings
from typing import Any

CHECKED_PYTHON_VERSIONS = ("3.11", "3.12", "3.13", "3.14")


class UnknownSyntax(ValueError):
    """A parsed node kind (or constant type) the encoding's schema does not
    know: the caller reads the declarations as written."""


# node kind -> (tag, fields in order; a field name ending in "*" is a list).
_SCHEMA: dict[type, tuple[str, tuple[str, ...]]] = {
    ast.Expression: ("expression", ("body",)),
    ast.Name: ("name", ("id",)),
    ast.Attribute: ("attribute", ("value", "attr")),
    ast.UnaryOp: ("unary", ("op", "operand")),
    ast.BinOp: ("binary", ("left", "op", "right")),
    ast.BoolOp: ("bool", ("op", "values*")),
    ast.Compare: ("compare", ("left", "ops*", "comparators*")),
    ast.IfExp: ("if", ("test", "body", "orelse")),
    ast.Call: ("call", ("func", "args*", "keywords*")),
    ast.keyword: ("keyword", ("arg", "value")),
    ast.Tuple: ("tuple", ("elts*",)),
    ast.List: ("list", ("elts*",)),
    ast.Dict: ("dict", ("keys*", "values*")),
    ast.Subscript: ("subscript", ("value", "slice")),
}

_OPERATORS: dict[type, str] = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.MatMult: "@",
    ast.Div: "/",
    ast.Mod: "%",
    ast.Pow: "**",
    ast.LShift: "<<",
    ast.RShift: ">>",
    ast.BitOr: "|",
    ast.BitXor: "^",
    ast.BitAnd: "&",
    ast.FloorDiv: "//",
    ast.Invert: "~",
    ast.Not: "not",
    ast.UAdd: "u+",
    ast.USub: "u-",
    ast.And: "and",
    ast.Or: "or",
    ast.Eq: "==",
    ast.NotEq: "!=",
    ast.Lt: "<",
    ast.LtE: "<=",
    ast.Gt: ">",
    ast.GtE: ">=",
    ast.Is: "is",
    ast.IsNot: "is not",
    ast.In: "in",
    ast.NotIn: "not in",
}


def parse_expression(text: str) -> ast.Expression | None:
    """``text`` parsed as a Python expression, or None when it is none
    (warnings of the parser, e.g. invalid escapes, silenced)."""

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return ast.parse(text, mode="eval")
        except (SyntaxError, ValueError):
            return None


def encode_node(node: Any) -> object:
    """The canonical form of a parsed node (the module docstring)."""

    if node is None:
        return None
    if isinstance(node, ast.Constant):
        return ["constant", *encode_constant(node.value)]
    operator = _OPERATORS.get(type(node))
    if operator is not None:
        return operator
    found = _SCHEMA.get(type(node))
    if found is None:
        raise UnknownSyntax(f"no encoding for the syntax node {type(node).__name__}")
    tag, fields = found
    out: list[object] = [tag]
    for field in fields:
        if field.endswith("*"):
            out.append([encode_node(item) for item in getattr(node, field[:-1])])
        else:
            value = getattr(node, field)
            out.append(value if isinstance(value, str) else encode_node(value))
    return out


def encode_constant(value: object) -> list[object]:
    """``[type, exact text]`` of a constant (the module docstring)."""

    if value is None:
        return ["none"]
    if isinstance(value, bool):
        return ["bool", "true" if value else "false"]
    if isinstance(value, int):
        return ["int", str(value)]
    if isinstance(value, float):
        return ["float", value.hex()]
    if isinstance(value, complex):
        return ["complex", value.real.hex(), value.imag.hex()]
    if isinstance(value, str):
        return ["str", value]
    raise UnknownSyntax(f"no encoding for the constant type {type(value).__name__}")


def encode_text(text: str) -> object:
    """A string of a declaration: its parsed expression's canonical form, or
    ``["text", text]`` for a string that is no expression."""

    tree = parse_expression(text)
    if tree is None:
        return ["text", text]
    return ["parsed", encode_node(tree)]


def encode_value(value: object) -> object:
    """A declaration value with every string encoded (``encode_text``),
    mappings by sorted keys, sequences in order and numbers tagged
    (``encode_constant``)."""

    if isinstance(value, str):
        return encode_text(value)
    if value is None or isinstance(value, (bool, int, float, complex)):
        return encode_constant(value)
    if isinstance(value, dict) or hasattr(value, "items"):
        return [
            "map",
            [[str(key), encode_value(item)] for key, item in sorted(value.items())],  # type: ignore[union-attr]
        ]
    if isinstance(value, (list, tuple)):
        return ["seq", [encode_value(item) for item in value]]
    raise UnknownSyntax(f"no encoding for the value type {type(value).__name__}")


def digest(value: object) -> str:
    """The sha256 of the canonical JSON of an encoded value."""

    text = json.dumps(value, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(text.encode("ascii")).hexdigest()


# ------------------------------------------------- numeric external values


def is_numeric_text(text: object) -> bool:
    """Whether ``text`` is one of the numeric representations a UFO loader or
    a restriction card writes for an external parameter's value:
    ``ufo_model_loader.raw._expression`` writes an int in decimal, a float by
    ``repr``, a ``Decimal`` by ``str`` (e.g. ``4.70``, ``1E+2``), a
    ``Fraction`` as ``(p/q)`` and a complex as ``complex(re, im)``; a
    restriction writes ``complex(re, im)`` with the card's literals. On the
    parsed tree: a signed int or float literal, an exact integer ratio
    ``(p/q)`` with a signed int ``p`` and a nonzero int ``q``, or
    ``complex(a, b)`` of two such numbers. Nothing else (no name, call or
    other operation)."""

    if not isinstance(text, str):
        return False
    tree = parse_expression(text)
    if tree is None:
        return False
    node = tree.body
    if _number(node):
        return True
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "complex"
        and not node.keywords
        and len(node.args) == 2
        and all(_number(argument) for argument in node.args)
    )


def _number(node: ast.AST) -> bool:
    """A signed int or float literal, or an exact integer ratio p / q with a
    signed int p and an int q != 0."""

    if _signed_literal(node, (int, float)):
        return True
    return (
        isinstance(node, ast.BinOp)
        and isinstance(node.op, ast.Div)
        and _signed_literal(node.left, (int,))
        and _signed_literal(node.right, (int,))
        and _literal_value(node.right) != 0
    )


def _signed_literal(node: ast.AST, types: tuple[type, ...]) -> bool:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        node = node.operand
    return (
        isinstance(node, ast.Constant)
        and type(node.value) in types
        and not isinstance(node.value, bool)
    )


def _literal_value(node: ast.AST) -> object:
    if isinstance(node, ast.UnaryOp):
        value = _literal_value(node.operand)
        return -value if isinstance(node.op, ast.USub) else value  # type: ignore[operator]
    return node.value  # type: ignore[attr-defined]


# ------------------------------------------------- the sheet certificate


# The fields a restriction card or a numeric value override rewrites on an
# external parameter (``loops.model_restrictions.prepare_loop_restrictions``,
# ``ufo_model_loader.raw.capture_raw_ufo_model(value_overrides=...)``).
RESTRICTION_FIELDS = ("value", "value_source")


def sheet_certificate(
    collections: dict[str, list[dict[str, Any]]],
    bindings: dict[str, Any],
    scope: object,
) -> str | None:
    """The sha256 of a model's complete declarations (plain records: the
    collections' records with ``name``, ``id``, ``ufo_type`` and ``fields``,
    the helper binding map and its scope) in this module's encoding, except
    the ``RESTRICTION_FIELDS`` of an external parameter whose value is
    numeric (``is_numeric_text``); None when a string parses to a node kind
    the encoding does not know (the caller reads the model as written)."""

    try:
        encoded = [
            "declarations",
            [
                [
                    str(name),
                    [_record_encoding(str(name), record) for record in records],
                ]
                for name, records in sorted(collections.items())
            ],
            encode_value(bindings),
            encode_value(scope),
        ]
    except UnknownSyntax:
        return None
    return digest(encoded)


def _record_encoding(collection: str, record: dict[str, Any]) -> object:
    fields = dict(record["fields"])
    value = fields.get("value")
    if (
        collection == "parameters"
        and fields.get("nature") == "external"
        and isinstance(value, dict)
        and value.get("kind") == "expression"
        and is_numeric_text(value.get("expression"))
    ):
        for key in RESTRICTION_FIELDS:
            fields.pop(key, None)
    return encode_value(
        {
            "name": record.get("name"),
            "id": record.get("id"),
            "ufo_type": record.get("ufo_type"),
            "fields": fields,
        }
    )


__all__ = [
    "CHECKED_PYTHON_VERSIONS",
    "RESTRICTION_FIELDS",
    "UnknownSyntax",
    "digest",
    "encode_constant",
    "encode_node",
    "encode_text",
    "encode_value",
    "is_numeric_text",
    "parse_expression",
    "sheet_certificate",
]
