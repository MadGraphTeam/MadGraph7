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

import hashlib
import json
import re
from typing import Any

CHECKED_PYTHON_VERSIONS = ("3.11", "3.12", "3.13", "3.14")

# The fields a restriction card or a numeric value override rewrites on an
# external parameter (``loops.model_restrictions.prepare_loop_restrictions``,
# ``ufo_model_loader.raw.capture_raw_ufo_model(value_overrides=...)``).
RESTRICTION_FIELDS = ("value", "value_source")

# The numeric representations of an external value, as a strict grammar:
# a signed int or float literal (``ufo_model_loader.raw._expression`` writes an
# int in decimal, a float by ``repr``, a ``Decimal`` by ``str``: ``4.70``,
# ``1E+2``), an exact integer ratio ``(p/q)`` (a ``Fraction``; q != 0, checked
# below), or ``complex(a, b)`` of two of those (a complex value, or a
# restriction card's complex parameter).
_LITERAL = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_RATIO = r"\(\s*[+-]?\d+\s*/\s*[+-]?(?P<{q}>\d+)\s*\)"
_SCALAR = r"(?:{literal}|{ratio})"
_NUMERIC = re.compile(
    r"\s*(?:{a}|complex\(\s*{b}\s*,\s*{c}\s*\))\s*".format(
        a=_SCALAR.format(literal=_LITERAL, ratio=_RATIO.format(q="q0")),
        b=_SCALAR.format(literal=_LITERAL, ratio=_RATIO.format(q="q1")),
        c=_SCALAR.format(literal=_LITERAL, ratio=_RATIO.format(q="q2")),
    )
)


def is_numeric_text(text: object) -> bool:
    """Whether ``text`` is one of the numeric representations of an external
    parameter's value (the grammar above): a signed int or float literal, an
    exact integer ratio ``(p/q)`` with ``q != 0``, or ``complex(a, b)`` of two
    such numbers. Nothing else (no name, call or other operation)."""

    if not isinstance(text, str):
        return False
    match = _NUMERIC.fullmatch(text)
    if match is None:
        return False
    return all(
        int(denominator) != 0
        for denominator in match.group("q0", "q1", "q2")
        if denominator is not None
    )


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
    "sheet_certificate",
]
