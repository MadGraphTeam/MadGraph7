# SPDX-License-Identifier: 0BSD
"""The fingerprint of a UFO model's exact executed declarations.

The sheet certificate of a loop model (``loops.shipped_profiles``) is the
sha256 of the very strings the scalar front end executes and the helper
rewriter decides on: every record of every collection with its fields as
written (each string character for character, no parse, no normalisation),
and the helper binding map with its scope. The one exception is what a
restriction card or a numeric value override rewrites: the ``value`` and
``value_source`` of an external parameter whose value text is a number. This
module does not decide that: the caller passes the decision (``numeric``),
which is the scalar front end's own lowering of the text
(``loops.scalar_frontend.external_number``), so no second reader of the text
exists.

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
from collections.abc import Callable
from typing import Any

CHECKED_PYTHON_VERSIONS = ("3.11", "3.12", "3.13", "3.14")

# The fields a restriction card or a numeric value override rewrites on an
# external parameter (``loops.model_restrictions.prepare_loop_restrictions``,
# ``ufo_model_loader.raw.capture_raw_ufo_model(value_overrides=...)``).
RESTRICTION_FIELDS = ("value", "value_source")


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
    *,
    numeric: Callable[[object], bool],
) -> str:
    """The sha256 of a model's complete executed declarations: every record
    of the collections exactly as written, the helper binding map and its
    scope, except the ``RESTRICTION_FIELDS`` of an external parameter whose
    value text is a number by ``numeric``. This module reads no value text
    itself: ``numeric`` is the scalar front end's own decision
    (``loops.scalar_frontend.external_number``, through
    ``loops.shipped_profiles.real_mass_sheet_certificate``), so a value is
    excluded exactly when the lowering reads it as a number."""

    return digest(
        [
            "declarations",
            [
                [
                    str(name),
                    [_record(str(name), record, numeric) for record in records],
                ]
                for name, records in sorted(collections.items())
            ],
            bindings,
            scope,
        ]
    )


def _record(
    collection: str, record: dict[str, Any], numeric: Callable[[object], bool]
) -> object:
    record = dict(record)
    fields = dict(record["fields"])
    value = fields.get("value")
    if (
        collection == "parameters"
        and fields.get("nature") == "external"
        and isinstance(value, dict)
        and value.get("kind") == "expression"
        and numeric(value.get("expression"))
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
    "sheet_certificate",
]
