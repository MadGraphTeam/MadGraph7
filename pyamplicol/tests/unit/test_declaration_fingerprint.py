# SPDX-License-Identifier: 0BSD
"""The fingerprint of the exact executed declarations behind the sheet
certificate (pyamplicol._internal.declaration_fingerprint).

Stdlib and pytest only: CI's compatibility job runs this file on every
supported CPython (3.11 to 3.14). The invariant: equal certificate =>
identical executed strings (character for character) => identical lowering
and helper rewrite set; the one exception is the numeric value of an external
parameter. The shipped electroweak models' certificates are computed from
their repaired declarations (tests/fixtures/loop/real_mass_sheet) and must be
the recorded ones on every interpreter.
"""

from __future__ import annotations

import gzip
import json
import sys
from decimal import Decimal
from pathlib import Path

import pytest

from pyamplicol._internal.declaration_fingerprint import (
    CHECKED_PYTHON_VERSIONS,
    is_numeric_text,
    literal_fraction,
    sheet_certificate,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "loop" / "real_mass_sheet"

# The recorded certificates of the shipped copies
# (loops.shipped_profiles.REAL_MASS_PRINCIPAL_CERTIFICATES; this file does
# not import it, so that it runs without the package's dependencies).
SHIPPED = {
    "loop_qcd_qed_sm": (
        "862461f6e87d6c66136f992a8badfe8e8404cca729bae149df99284a4caee04f"
    ),
    "loop_qcd_qed_sm_Gmu": (
        "c426649a38b370874c9ecf5be253ea59c92dcfcbca9dd12a15b98b5d49b77c4c"
    ),
}


def test_the_interpreter_is_one_the_fingerprint_was_checked_on():
    assert f"{sys.version_info.major}.{sys.version_info.minor}" in (
        CHECKED_PYTHON_VERSIONS
    )


@pytest.mark.parametrize(
    ("text", "numeric"),
    [
        ("82", True),
        ("-82", True),
        ("+82", True),
        ("82.0", True),
        ("4.70", True),
        ("1E+2", True),
        ("1.32506980e+02", True),
        (".5", True),
        ("2.0000000000000000000000001", True),
        ("(82/1)", True),
        ("(-1/2)", True),
        ("complex(82.0,0.0)", True),
        ("complex(4.5, 0)", True),
        ("complex(-1.5,0.0)", True),
        ("complex((1/2),0.0)", True),
        ("complex(-(1/2),0.0)", False),
        ("-(1/2)", False),
        ("1/2", False),
        ("(82/0)", False),
        ("complex(1,(1/0))", False),
        ("(1.5/2)", False),
        ("82+0", False),
        ("MT", False),
        ("cmath.sqrt(4)", False),
        ("complex(MT,0)", False),
        ("complex(1,2,3)", False),
        ("complex(1)", False),
        ("True", False),
        ("inf", False),
        ("1_000", True),
        ("8_2.0", True),
        ("0x52", True),
        ("0o122", True),
        ("0b1010010", True),
        ("-0x52", True),
        ("(0x52/1_0)", True),
        ("complex(8_2.0, 0x0)", True),
        ("82.", True),
        ("82.0 ", True),
        ("(82/0x0)", False),
        ("8__2.0", False),
        ("07", False),
        (" 82.0", False),
        ("82j", False),
        ("--82", False),
        ("82 # c", False),
        ("\uff11\uff12", False),
        ("reglogp(1)", False),
        ("", False),
    ],
)
def test_numeric_external_values(text, numeric):
    """The numeric representations of an external value, in the tokens of
    Python's own tokenizer of a text Python parses (the scalar front end's
    reading of numbers): signed real int and float literals in any Python
    spelling (digit separators, base prefixes), the exact ratio (p/q) of
    integer literals with q != 0, and complex(a, b) of those. A text Python
    does not parse (non-ASCII digits, a leading zero, leading whitespace in
    an expression) is none, nor is an imaginary literal."""

    assert is_numeric_text(text) is numeric


@pytest.mark.parametrize(
    ("token", "value"),
    [
        ("82", 82),
        ("8_2.0", 82),
        ("0x52", 82),
        ("0o122", 82),
        ("0b1010010", 82),
        ("4.70", Decimal("4.7")),
        ("1E+2", 100),
        (".5", Decimal("0.5")),
    ],
)
def test_a_number_token_reads_as_its_exact_value(token, value):
    """``literal_fraction``, the scalar front end's reading of a number
    token, is the token's exact value in every Python spelling."""

    from fractions import Fraction

    assert literal_fraction(token) == Fraction(value)


def _model(external_value, internal="2*MT", helper="cmath.log(z)"):
    """A minimal model: an external MT with the given value text and an
    internal parameter, bound to one helper."""

    return (
        {
            "functions": [
                {
                    "name": "reglogm",
                    "id": 0,
                    "ufo_type": "Function",
                    "fields": {"arguments": ["z"], "expr": helper},
                }
            ],
            "parameters": [
                {
                    "name": "MT",
                    "id": 0,
                    "ufo_type": "Parameter",
                    "fields": {
                        "nature": "external",
                        "value": {"kind": "expression", "expression": external_value},
                        "value_source": {"kind": "override"},
                    },
                },
                {
                    "name": "X",
                    "id": 1,
                    "ufo_type": "Parameter",
                    "fields": {
                        "nature": "internal",
                        "value": {"kind": "expression", "expression": internal},
                    },
                },
            ],
        },
        {"reglogm": 0},
        "function_library",
    )


def test_numeric_representations_of_an_external_value_share_the_certificate():
    reference = sheet_certificate(*_model("82"))
    for text in ("82.0", "(82/1)", "complex(82,0)", "complex(82.0,0.0)", "1.73E+2"):
        assert sheet_certificate(*_model(text)) == reference, text
    # An expression in an external value is another model.
    assert sheet_certificate(*_model("80+2")) != reference


@pytest.mark.parametrize(
    ("internal", "helper"),
    [
        ("2.0000000000000000000000001*MT", "cmath.log(z)"),
        ("2.0*MT", "cmath.log(z)"),
        ("2*MT ", "cmath.log(z)"),
        ("(2*MT)", "cmath.log(z)"),
        ("2*MT", "(cmath.log(z))"),
        ("2*MT", "cmath.log( z )"),
    ],
)
def test_every_other_spelling_is_another_model(internal, helper):
    """An executed string that differs in any character (a literal that
    rounds to the same binary64, redundant parentheses or spaces) is another
    model, however equivalent it looks."""

    assert sheet_certificate(*_model("82")) != sheet_certificate(
        *_model("82", internal=internal, helper=helper)
    )


def test_a_value_object_is_not_its_text():
    """A non-string value (a Decimal value override) is tagged by its type,
    never equal to the string of the same text in an executed position."""

    collections, bindings, scope = _model("82")
    as_object = json.loads(json.dumps(collections))
    as_object["parameters"][1]["fields"]["value"]["expression"] = Decimal("2")
    as_text = json.loads(json.dumps(collections))
    as_text["parameters"][1]["fields"]["value"]["expression"] = "2"
    assert sheet_certificate(as_object, bindings, scope) != sheet_certificate(
        as_text, bindings, scope
    )


@pytest.mark.parametrize("model", sorted(SHIPPED))
def test_shipped_certificates_on_every_interpreter(model):
    """The repaired declarations of the shipped electroweak models give
    their recorded certificate on this interpreter."""

    with gzip.open(FIXTURES / f"{model}.declarations.json.gz", "rt") as handle:
        payload = json.load(handle)
    certificate = sheet_certificate(
        payload["collections"], payload["bindings"], payload["scope"]
    )
    assert certificate == SHIPPED[model]
