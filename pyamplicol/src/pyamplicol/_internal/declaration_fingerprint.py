# SPDX-License-Identifier: 0BSD
"""The fingerprint of a UFO model's exact executed declarations.

The sheet certificate of a loop model (``loops.shipped_profiles``) is the
sha256 of the very strings the scalar front end executes and the helper
rewriter decides on: every record of every collection with its fields as
written (each string character for character, no parse, no normalisation),
and the helper binding map with its scope. The one exception is what a
restriction card or a numeric value override rewrites: the ``value`` and
``value_source`` of an external parameter whose value is one of the loader's
numeric representations (``is_numeric_text``).

So two models share a certificate only when every string they execute is the
same text: an equivalent spelling (``2.0000000000000000000000001`` for
``2.0``, a body in redundant parentheses) is another model. The fingerprint
is canonical JSON (sorted keys, no whitespace, ASCII), the same on every
interpreter by construction (``CHECKED_PYTHON_VERSIONS``;
``tests/unit/test_declaration_fingerprint.py``, which CI runs on each).

Stdlib only: the lightweight compatibility job imports it without the
package's native or symbolic dependencies.
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import tokenize
from fractions import Fraction
from typing import Any

CHECKED_PYTHON_VERSIONS = ("3.11", "3.12", "3.13", "3.14")

# The fields a restriction card or a numeric value override rewrites on an
# external parameter (``loops.model_restrictions.prepare_loop_restrictions``,
# ``ufo_model_loader.raw.capture_raw_ufo_model(value_overrides=...)``).
RESTRICTION_FIELDS = ("value", "value_source")

# The numeric representations of an external value (``is_numeric_text``): a
# signed real number literal (``ufo_model_loader.raw._expression`` writes an
# int in decimal, a float by ``repr``, a ``Decimal`` by ``str``: ``4.70``,
# ``1E+2``; a model or a value override may spell it in any Python real
# literal syntax: ``8_2.0``, ``0x52``), an exact integer ratio ``(p/q)`` (a
# ``Fraction``; q != 0), or ``complex(a, b)`` of two of those (a complex
# value, or a restriction card's complex parameter). A literal is what
# Python's own tokenizer reads as a NUMBER token, of the value
# ``literal_fraction`` gives it: the scalar front end lowers number tokens with
# the same function (``loops.scalar_frontend``), so what is recognised here is
# exactly what is lowered as that number; a text Python does not parse as an
# expression (e.g. non-ASCII digits such as ``\uff11\uff12``) is no number.
_SIGNS = ("+", "-")
_SKIPPED = frozenset(
    {
        tokenize.ENCODING,
        tokenize.NEWLINE,
        tokenize.NL,
        tokenize.INDENT,
        tokenize.DEDENT,
        tokenize.ENDMARKER,
    }
)


def literal_fraction(token: str) -> Fraction:
    """The exact value of a real Python number token (``tokenize.NUMBER``,
    no imaginary suffix): a base-prefixed integer (``0x52``, ``0o``, ``0b``)
    by ``int(token, 0)``, any other int or float literal (digit separators
    included) by ``Fraction``. The scalar front end's reading of a number."""

    if token.lower().startswith(("0x", "0o", "0b")):
        return Fraction(int(token, 0))
    return Fraction(token)


def _tokens(text: str) -> list[tuple[int, str]] | None:
    try:
        ast.parse(text, mode="eval")
        found = [
            (token.type, token.string)
            for token in tokenize.generate_tokens(io.StringIO(text).readline)
            if token.type not in _SKIPPED
        ]
    except (SyntaxError, ValueError, tokenize.TokenError):
        return None
    return found


def _number(tokens: list[tuple[int, str]], at: int) -> tuple[int, bool] | None:
    """A real number token at ``at``: (the next position, whether it is an
    integer literal), else None."""

    if at >= len(tokens) or tokens[at][0] != tokenize.NUMBER:
        return None
    token = tokens[at][1]
    if token.lower().endswith("j"):
        return None
    try:
        kind = type(ast.literal_eval(token))
        literal_fraction(token)
    except (SyntaxError, ValueError):
        return None
    return at + 1, kind is int


def _signed(tokens: list[tuple[int, str]], at: int) -> tuple[int, bool] | None:
    """``_number`` after at most one sign."""

    if at < len(tokens) and tokens[at][0] == tokenize.OP and tokens[at][1] in _SIGNS:
        at += 1
    return _number(tokens, at)


def _op(tokens: list[tuple[int, str]], at: int | None, text: str) -> int | None:
    if at is not None and at < len(tokens) and tokens[at] == (tokenize.OP, text):
        return at + 1
    return None


def _scalar(tokens: list[tuple[int, str]], at: int | None) -> int | None:
    """A signed real literal, or ``(p/q)`` of signed integer literals with
    q != 0, at ``at``: the next position, else None."""

    if at is None:
        return None
    found = _signed(tokens, at)
    if found is not None:
        return found[0]
    after = _op(tokens, at, "(")
    numerator = None if after is None else _signed(tokens, after)
    if numerator is None or not numerator[1]:
        return None
    after = _op(tokens, numerator[0], "/")
    denominator = None if after is None else _signed(tokens, after)
    if denominator is None or not denominator[1]:
        return None
    if literal_fraction(tokens[denominator[0] - 1][1]) == 0:
        return None
    return _op(tokens, denominator[0], ")")


def is_numeric_text(text: object) -> bool:
    """Whether ``text`` is one of the numeric representations of an external
    parameter's value (above): a signed real number literal, an exact
    integer ratio ``(p/q)`` with ``q != 0``, or ``complex(a, b)`` of two such
    numbers, in the tokens of Python's own tokenizer (whitespace free) of a
    text Python parses as an expression. Nothing else (no name, call or
    other operation)."""

    if not isinstance(text, str):
        return False
    tokens = _tokens(text)
    if not tokens:
        return False
    if tokens[0] == (tokenize.NAME, "complex"):
        real = _scalar(tokens, _op(tokens, 1, "("))
        at = _op(tokens, _scalar(tokens, _op(tokens, real, ",")), ")")
    else:
        at = _scalar(tokens, 0)
    return at == len(tokens)


def canonical_json(value: object) -> str:
    """``value`` (mappings, sequences, strings, numbers, booleans, None) as
    canonical JSON; any other object is tagged by its type and its ``str``
    (e.g. a ``Decimal`` or ``Fraction`` value override), never equal to a
    string of the same text."""

    return json.dumps(
        _plain(value), sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )


def _plain(value: object) -> object:
    if isinstance(value, str) or value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value
    if isinstance(value, dict) or hasattr(value, "items"):
        return {str(k): _plain(v) for k, v in value.items()}  # type: ignore[union-attr]
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return {"__type__": type(value).__name__, "text": str(value)}


def digest(value: object) -> str:
    """The sha256 of ``canonical_json(value)``."""

    return hashlib.sha256(canonical_json(value).encode("ascii")).hexdigest()


def sheet_certificate(
    collections: dict[str, list[dict[str, Any]]],
    bindings: dict[str, Any],
    scope: object,
) -> str:
    """The sha256 of a model's complete executed declarations: every record
    of the collections exactly as written, the helper binding map and its
    scope, except the ``RESTRICTION_FIELDS`` of an external parameter whose
    value is numeric (``is_numeric_text``)."""

    return digest(
        [
            "declarations",
            [
                [str(name), [_record(str(name), record) for record in records]]
                for name, records in sorted(collections.items())
            ],
            bindings,
            scope,
        ]
    )


def _record(collection: str, record: dict[str, Any]) -> object:
    record = dict(record)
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
    record["fields"] = fields
    return record


__all__ = [
    "CHECKED_PYTHON_VERSIONS",
    "RESTRICTION_FIELDS",
    "canonical_json",
    "digest",
    "is_numeric_text",
    "literal_fraction",
    "sheet_certificate",
]
