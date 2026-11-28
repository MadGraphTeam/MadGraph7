# SPDX-License-Identifier: 0BSD
"""The interpreter-independent declaration encoding of the sheet certificate
(pyamplicol._internal.declaration_encoding).

Stdlib and pytest only: CI's compatibility job runs this file on every
supported CPython (3.11 to 3.14), so a change of the parser's trees or of the
encoding on any of them fails here. The expected encodings are literals; the
shipped electroweak models' certificates are computed from their repaired
declarations (tests/fixtures/loop/real_mass_sheet) and must be the
recorded ones on every interpreter.
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import pytest

from pyamplicol._internal.declaration_encoding import (
    CHECKED_PYTHON_VERSIONS,
    UnknownSyntax,
    encode_text,
    is_numeric_text,
    sheet_certificate,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "loop" / "real_mass_sheet"

# The recorded certificates of the shipped copies
# (loops.shipped_profiles.REAL_MASS_PRINCIPAL_CERTIFICATES; this file does
# not import it, so that it runs without the package's dependencies).
SHIPPED = {
    "loop_qcd_qed_sm": (
        "25c04c8b26034ed605b6aa89645ef6b460b3e36cdca190029c123fffd06599f5"
    ),
    "loop_qcd_qed_sm_Gmu": (
        "71767e853906756649f7bf4290ad203b0a4c98a530acd5a2fb1549721980057a"
    ),
}

ENCODINGS = [
    ("f()", ["parsed", ["expression", ["call", ["name", "f"], [], []]]]),
    (
        "reglogm(z)",
        ["parsed", ["expression", ["call", ["name", "reglogm"], [["name", "z"]], []]]],
    ),
    (
        "(reglogm)(z)",
        ["parsed", ["expression", ["call", ["name", "reglogm"], [["name", "z"]], []]]],
    ),
    (
        "cmath.log(z, base=2)",
        [
            "parsed",
            [
                "expression",
                [
                    "call",
                    ["attribute", ["name", "cmath"], "log"],
                    [["name", "z"]],
                    [["keyword", "base", ["constant", "int", "2"]]],
                ],
            ],
        ],
    ),
    (
        "complex(0,1)*MT**2",
        [
            "parsed",
            [
                "expression",
                [
                    "binary",
                    [
                        "call",
                        ["name", "complex"],
                        [["constant", "int", "0"], ["constant", "int", "1"]],
                        [],
                    ],
                    "*",
                    ["binary", ["name", "MT"], "**", ["constant", "int", "2"]],
                ],
            ],
        ],
    ),
    (
        "-(2.5)",
        [
            "parsed",
            [
                "expression",
                ["unary", "u-", ["constant", "float", "0x1.4000000000000p+1"]],
            ],
        ],
    ),
    (
        "1e-05",
        ["parsed", ["expression", ["constant", "float", "0x1.4f8b588e368f1p-17"]]],
    ),
    (
        "(82/1)",
        [
            "parsed",
            [
                "expression",
                ["binary", ["constant", "int", "82"], "/", ["constant", "int", "1"]],
            ],
        ],
    ),
    (
        "x if c == 0.0 else y",
        [
            "parsed",
            [
                "expression",
                [
                    "if",
                    [
                        "compare",
                        ["name", "c"],
                        ["=="],
                        [["constant", "float", "0x0.0p+0"]],
                    ],
                    ["name", "x"],
                    ["name", "y"],
                ],
            ],
        ],
    ),
    (
        "not a and b or c",
        [
            "parsed",
            [
                "expression",
                [
                    "bool",
                    "or",
                    [
                        [
                            "bool",
                            "and",
                            [["unary", "not", ["name", "a"]], ["name", "b"]],
                        ],
                        ["name", "c"],
                    ],
                ],
            ],
        ],
    ),
    (
        "z.real < 0.0 and z.imag > 0.0",
        [
            "parsed",
            [
                "expression",
                [
                    "bool",
                    "and",
                    [
                        [
                            "compare",
                            ["attribute", ["name", "z"], "real"],
                            ["<"],
                            [["constant", "float", "0x0.0p+0"]],
                        ],
                        [
                            "compare",
                            ["attribute", ["name", "z"], "imag"],
                            [">"],
                            [["constant", "float", "0x0.0p+0"]],
                        ],
                    ],
                ],
            ],
        ],
    ),
    (
        "{0: 'a', -1: 'b'}",
        [
            "parsed",
            [
                "expression",
                [
                    "dict",
                    [
                        ["constant", "int", "0"],
                        ["unary", "u-", ["constant", "int", "1"]],
                    ],
                    [["constant", "str", "a"], ["constant", "str", "b"]],
                ],
            ],
        ],
    ),
    (
        "x[0]",
        [
            "parsed",
            ["expression", ["subscript", ["name", "x"], ["constant", "int", "0"]]],
        ],
    ),
    ("'s'", ["parsed", ["expression", ["constant", "str", "s"]]]),
    ("True", ["parsed", ["expression", ["constant", "bool", "true"]]]),
    ("None", ["parsed", ["expression", ["constant", "none"]]]),
    (
        "3j",
        [
            "parsed",
            ["expression", ["constant", "complex", "0x0.0p+0", "0x1.8000000000000p+1"]],
        ],
    ),
    ("\\delta Z", ["text", "\\delta Z"]),
    (
        "(1, [2])",
        [
            "parsed",
            [
                "expression",
                [
                    "tuple",
                    [["constant", "int", "1"], ["list", [["constant", "int", "2"]]]],
                ],
            ],
        ],
    ),
]


def test_the_interpreter_is_one_the_schema_was_checked_on():
    assert f"{sys.version_info.major}.{sys.version_info.minor}" in (
        CHECKED_PYTHON_VERSIONS
    )


@pytest.mark.parametrize("text,expected", ENCODINGS, ids=[t for t, _ in ENCODINGS])
def test_encoding_is_the_literal_on_every_interpreter(text, expected):
    """Each encoding is spelled out; a call keeps its empty argument and
    keyword lists (which ast.dump drops from 3.13 on), parentheses and
    spacing do not count, and a string that is no expression is text."""

    assert json.loads(json.dumps(encode_text(text))) == expected


@pytest.mark.parametrize(
    "text", ["lambda x: x", "[i for i in y]", "sum(i for i in y)", "f(*x)", "x[1:2]"]
)
def test_unknown_syntax_is_refused(text):
    with pytest.raises(UnknownSyntax):
        encode_text(text)


@pytest.mark.parametrize(
    "text,numeric",
    [
        ("82", True),
        ("-82", True),
        ("82.0", True),
        ("4.70", True),
        ("1E+2", True),
        ("1.32506980e+02", True),
        ("(82/1)", True),
        ("(-1/2)", True),
        ("complex(82.0,0.0)", True),
        ("complex(4.5,0)", True),
        ("complex(-1.5,0.0)", True),
        ("complex(-(1/2),0.0)", False),
        ("(82/0)", False),
        ("(1.5/2)", False),
        ("82+0", False),
        ("MT", False),
        ("cmath.sqrt(4)", False),
        ("complex(MT,0)", False),
        ("complex(1,2,3)", False),
        ("True", False),
        ("reglogp(1)", False),
    ],
)
def test_numeric_external_values(text, numeric):
    """Exactly the representations a loader or a restriction card writes for
    an external value: int, float and Decimal literals, the exact integer
    ratio (p/q) with q != 0, complex(a, b) of those, with signs."""

    assert is_numeric_text(text) is numeric


def _model(external_value, internal="2*MT"):
    """A minimal model: an external MT with the given value text and an
    internal parameter, bound to one helper."""

    return (
        {
            "functions": [
                {
                    "name": "reglogm",
                    "id": 0,
                    "ufo_type": "Function",
                    "fields": {"arguments": ["z"], "expr": "cmath.log(z)"},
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
    # An expression in an external value, or another internal, is another model.
    assert sheet_certificate(*_model("80+2")) != reference
    assert sheet_certificate(*_model("82", internal="2.0*MT")) != reference
    assert sheet_certificate(*_model("82", internal="lambda: 1")) is None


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
