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
    sheet_certificate,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "loop" / "real_mass_sheet"

# The recorded certificates of the shipped copies, with the CKM21 fix
# loop-qcd-qed-sm-ckm21-goldstone-axial-v1 and the quark-Goldstone
# counterterm fixes loop-qcd-qed-sm-goldstone-counterterms-v1
# (loops.shipped_profiles.REAL_MASS_PRINCIPAL_CERTIFICATES; this file does
# not import it, so that it runs without the package's dependencies).
SHIPPED = {
    "loop_qcd_qed_sm": (
        "1ba8dcb7f9f83ea28429255d6df72c59042653fb375c62445b2c7c84fd2ab027"
    ),
    "loop_qcd_qed_sm_Gmu": (
        "613a1a3f01ef7ec17e70e64335a3473eaddead75a91e8a48864e5af8557c8369"
    ),
}


def test_the_interpreter_is_one_the_fingerprint_was_checked_on():
    assert f"{sys.version_info.major}.{sys.version_info.minor}" in (
        CHECKED_PYTHON_VERSIONS
    )


# The numbers the scalar front end reads the fixtures' external value texts as
# (``loops.scalar_frontend.external_number``, the one reader of such a text;
# this file runs without it). test_loop_real_mass_log_sheet.py checks the
# record against the lowering.
NUMBERS = json.loads((FIXTURES / "external_numbers.json").read_text())["numbers"]


def _recorded(text):
    """The recorded verdict of a fixture's external value text; a text the
    record lacks fails the test (it is no stand-in for the lowering)."""

    assert isinstance(text, str) and text in NUMBERS, text
    return True


def _numeric_as_82(text):
    """A stand-in decision for the plumbing tests below: the texts listed
    are numbers, any other is not."""

    return text in {"82", "82.0", "(82/1)", "complex(82,0)"}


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


def test_an_external_number_is_excluded_exactly_when_the_decision_says_so():
    """The value of an external parameter is excluded exactly when the
    caller's decision (``numeric``) says its text is a number; any other
    value text is part of the certificate as written."""

    reference = sheet_certificate(*_model("82"), numeric=_numeric_as_82)
    for text in ("82.0", "(82/1)", "complex(82,0)"):
        assert sheet_certificate(*_model(text), numeric=_numeric_as_82) == reference
    for text in ("80+2", "MT0"):
        assert sheet_certificate(*_model(text), numeric=_numeric_as_82) != reference
    # The decision is all that decides: the same texts, none a number.
    assert sheet_certificate(*_model("82"), numeric=lambda _: False) != (
        sheet_certificate(*_model("82.0"), numeric=lambda _: False)
    )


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

    edited = _model("82", internal=internal, helper=helper)
    assert sheet_certificate(*_model("82"), numeric=_numeric_as_82) != (
        sheet_certificate(*edited, numeric=_numeric_as_82)
    )


def test_a_value_object_is_not_its_text():
    """A non-string value (a Decimal value override) is tagged by its type,
    never equal to the string of the same text in an executed position."""

    collections, bindings, scope = _model("82")
    as_object = json.loads(json.dumps(collections))
    as_object["parameters"][1]["fields"]["value"]["expression"] = Decimal("2")
    as_text = json.loads(json.dumps(collections))
    as_text["parameters"][1]["fields"]["value"]["expression"] = "2"
    assert sheet_certificate(
        as_object, bindings, scope, numeric=_numeric_as_82
    ) != sheet_certificate(as_text, bindings, scope, numeric=_numeric_as_82)


@pytest.mark.parametrize("model", sorted(SHIPPED))
def test_shipped_certificates_on_every_interpreter(model):
    """The repaired declarations of the shipped electroweak models give
    their recorded certificate on this interpreter."""

    with gzip.open(FIXTURES / f"{model}.declarations.json.gz", "rt") as handle:
        payload = json.load(handle)
    certificate = sheet_certificate(
        payload["collections"],
        payload["bindings"],
        payload["scope"],
        numeric=_recorded,
    )
    assert certificate == SHIPPED[model]
