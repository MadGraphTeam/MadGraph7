# SPDX-License-Identifier: 0BSD
"""What a saved complex-mass model's non-executed fields can change in the
``cms-five-flavour-massive-b`` decision: nothing.

A saved current-build complex-mass model of loop_qcd_qed_sm_Gmu
(``model/compiled-model.json`` of a generation on the with_b_mass card with
MB fixed to zero, the reviewer's stage 1) is used as ``model.source`` for
u d~ > t b~ [QED] at the model's MB = 4.5 in the complex-mass scheme, which
is refused. Every field the evaluation does not execute is changed alone,
and the decision stays the refusal:

* ``raw_loop_model.metadata["complex_mass_scheme"]`` removed, and each of
  its keys changed (the reviewer's third reproduction: ``ee`` added to
  ``ones``);
* display and provenance fields: a TeX name, a particle's line style, a
  parameter's ``value_source`` and a helper's ``expression_source`` record
  (their non-``exact`` entries), the model's name.

The executed metadata keys (changing one alone can change a value the
runtime serves) are listed in the PR text with their reader; they are not
mutated here. The family recognition is memoised on the bytes of the whole
raw model: an edited copy checked before the genuine model (the reviewer's
fourth reproduction), and after it, give the decisions of a fresh
interpreter, in both call orders in one process.
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.loop_nightly

KEY = "cms-five-flavour-massive-b"
WIDTHS = {"WT": "0", "WZ": "2.49877", "WW": "2.09291", "WH": "0.00407468"}
PROCESS = "u d~ > t b~"


def _card(root: Path, source, process, corrections, *, fixed, restriction=None):
    fixed_text = ", ".join(f'{k} = "{v}"' for k, v in fixed.items())
    restricted = "" if restriction is None else f'restriction = "{restriction}"\n'
    card = root / "card.toml"
    root.mkdir(parents=True, exist_ok=True)
    card.write_text(
        f"""
action = "generate"
[model]
source = "{source}"
{restricted}cache_dir = "{root.parent / "model-cache"}"
[process]
entries = [{{expression = "{process}", name = "p"}}]
loop_coupling_orders = [{corrections}]
coupling_order_policy = "minimal"
[loop.preparation]
fixed_parameters = {{{fixed_text}}}
[loop.model.scheme]
mass_scheme = "complex-mass"
[generation]
output = "{root / "out"}"
emit_api_bundle = false
[generation.validation]
post_build_validation = false
"""
    )
    return card


def _decision(card: Path, process: str = PROCESS) -> tuple[str, ...]:
    """The dry run's blocker keys."""

    from pyamplicol.api import Generator, ProcessRequest, ProcessSet
    from pyamplicol.config import resolve_config

    processes = ProcessSet((ProcessRequest.parse(process, name="p"),))
    found = Generator(resolve_config(card)).plan(processes).unsupported_features
    return tuple(blocker.split(":")[0] for blocker in found)


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    """The reviewer's stage 1: e+ e- > m+ m- [QED] on the shipped G_mu
    model (with_b_mass) in the complex-mass scheme with MB fixed to zero;
    its saved model."""

    from pyamplicol.api import Generator, ProcessRequest, ProcessSet
    from pyamplicol.config import resolve_config
    from pyamplicol.models.loading import compile_model_source

    root = tmp_path_factory.mktemp("saved")
    compile_model_source(
        "loop_qcd_qed_sm_Gmu",
        restriction="with_b_mass",
        cache_dir=root / "model-cache",
    )
    card = _card(
        root / "stage1",
        "loop_qcd_qed_sm_Gmu",
        "e+ e- > m+ m-",
        '"QED"',
        fixed={**WIDTHS, "MB": "0"},
        restriction="with_b_mass",
    )
    output = root / "stage1" / "out"
    Generator(resolve_config(card)).generate(
        ProcessSet((ProcessRequest.parse("e+ e- > m+ m-", name="p"),)), output
    )
    path = output / "model" / "compiled-model.json"
    payload = json.loads(path.read_text())
    assert set(payload["raw_loop_model"]["metadata"]) >= {
        "complex_mass_scheme",
        "function_bindings",
        "function_binding_scope",
        "gauge",
        "restriction",
    }
    return root, path, payload


def _record(payload, collection, name):
    (found,) = [
        r
        for r in payload["raw_loop_model"]["collections"][collection]
        if r["name"] == name
    ]
    return found


def _mutations(payload):
    """(label, edit) for every non-executed field changed alone."""

    def scheme(edit):
        def apply(p):
            edit(p["raw_loop_model"]["metadata"]["complex_mass_scheme"])

        return apply

    def drop(p):
        p["raw_loop_model"]["metadata"].pop("complex_mass_scheme")

    out = [
        ("complex_mass_scheme removed", drop),
        ("complex_mass_scheme.masses emptied", scheme(lambda s: s["masses"].clear())),
        ("complex_mass_scheme.widths emptied", scheme(lambda s: s["widths"].clear())),
        ("complex_mass_scheme.real emptied", scheme(lambda s: s["real"].clear())),
        (
            "complex_mass_scheme.internal_widths claims WZ",
            scheme(lambda s: s["internal_widths"].append("WZ")),
        ),
        (
            "complex_mass_scheme.yukawas emptied",
            scheme(lambda s: s["yukawas"].clear()),
        ),
        (
            "complex_mass_scheme.cms_parameter removed",
            scheme(lambda s: s.update(cms_parameter=None)),
        ),
        (
            "complex_mass_scheme.reglog_convention source",
            scheme(lambda s: s.update(reglog_convention="source")),
        ),
        (
            "complex_mass_scheme.propagators emptied",
            scheme(lambda s: s["propagators"].clear()),
        ),
        # The reviewer's third reproduction.
        (
            "complex_mass_scheme.ones claims ee",
            scheme(lambda s: s["ones"].append("ee")),
        ),
        (
            "complex_mass_scheme.lines claims MB",
            scheme(lambda s: s["lines"].update(MB="LMASS_MB")),
        ),
    ]

    def texname(p):
        _record(p, "parameters", "MB")["fields"]["texname"] = "m_b"

    def line(p):
        _record(p, "particles", "b")["fields"]["line"] = "dashed"

    def value_source(p):
        source = _record(p, "parameters", "MB")["fields"]["value_source"]
        source["line"] = int(source.get("line") or 0) + 1000

    def expression_source(p):
        raw = p["raw_loop_model"]
        # The bound reglog (the model declares two records of that name).
        record = raw["collections"]["functions"][
            raw["metadata"]["function_bindings"]["reglog"]
        ]
        record["fields"]["expression_source"] = {
            **record["fields"]["expression_source"],
            "line": 1,
        }

    def name(p):
        p["raw_loop_model"]["name"] = "renamed_cms"

    out += [
        ("MB texname", texname),
        ("b line style", line),
        ("MB value_source line", value_source),
        ("reglog expression_source line", expression_source),
        ("model name", name),
    ]
    return out


def test_no_non_executed_field_changes_the_decision(saved):
    """Each non-executed field changed alone (``_mutations``): the dry run
    of u d~ > t b~ [QED] at MB = 4.5 on the edited saved model is the
    genuine one's refusal (the reviewer's ``ones`` edit served it)."""

    from pyamplicol.loops import model_domain

    root, _path, payload = saved
    # Each decision as a fresh interpreter makes it (the call orders:
    # ``test_both_call_orders_...``).
    model_domain._FAMILY.clear()
    genuine = _card(root / "genuine", _path, PROCESS, '"QED"', fixed=WIDTHS)
    assert _decision(genuine) == (KEY,)
    table = []
    for index, (label, edit) in enumerate(_mutations(payload)):
        edited = copy.deepcopy(payload)
        edit(edited)
        assert edited != payload, label
        target = root / f"mutated-{index}.json"
        target.write_text(json.dumps(edited))
        model_domain._FAMILY.clear()
        found = _decision(
            _card(root / f"mutated-{index}", target, PROCESS, '"QED"', fixed=WIDTHS)
        )
        table.append((label, found))
    print("\n| mutated alone | decision |\n| --- | --- |")
    for label, found in table:
        print(f"| {label} | {', '.join(found) or 'served'} |")
    assert all(found == (KEY,) for _label, found in table), table


def test_the_reviewers_ones_edit_is_refused_by_the_dry_run_and_generation(saved):
    """The reviewer's third reproduction through generation: ``ee`` added
    to the saved model's ``complex_mass_scheme.ones`` (declarations
    unchanged): u d~ > t b~ [QED] at MB = 4.5 is refused, typed, and writes
    nothing."""

    from pyamplicol.api import Generator, ProcessRequest, ProcessSet
    from pyamplicol.api.errors import GenerationError
    from pyamplicol.config import resolve_config
    from pyamplicol.loops import model_domain

    root, _path, payload = saved
    model_domain._FAMILY.clear()
    edited = copy.deepcopy(payload)
    edited["raw_loop_model"]["metadata"]["complex_mass_scheme"]["ones"].append("ee")
    target = root / "ones-ee.json"
    target.write_text(json.dumps(edited))
    card = _card(root / "ones-ee", target, PROCESS, '"QED"', fixed=WIDTHS)
    assert _decision(card) == (KEY,)
    output = root / "ones-ee" / "out"
    with pytest.raises(GenerationError) as refused:
        Generator(resolve_config(card)).generate(
            ProcessSet((ProcessRequest.parse(PROCESS, name="p"),)), output
        )
    assert getattr(refused.value, "key", None) == KEY
    assert not output.exists()


FRESH = """
import json, sys
from pyamplicol.api import Generator, ProcessRequest, ProcessSet
from pyamplicol.config import resolve_config
processes = ProcessSet((ProcessRequest.parse(sys.argv[2], name="p"),))
found = Generator(resolve_config(sys.argv[1])).plan(processes).unsupported_features
print(json.dumps([b.split(":")[0] for b in found]))
"""


def _fresh(card: Path) -> tuple[str, ...]:
    run = subprocess.run(
        [sys.executable, "-c", FRESH, str(card), PROCESS],
        capture_output=True,
        text=True,
        check=True,
        timeout=3600,
    )
    return tuple(json.loads(run.stdout.strip().splitlines()[-1]))


def test_both_call_orders_in_one_process_are_a_fresh_interpreters(saved):
    """The reviewer's fourth reproduction: the edited saved model (``ee``
    claimed in ``ones``) checked first, then the untouched genuine one, and
    the reverse, in one process (the recognition memo cleared before each
    order), give a fresh interpreter's decisions for each model: refused
    every time (the memo keyed on the collections and bindings alone served
    the genuine model after the edited copy, 16.5 % low)."""

    from pyamplicol.loops import model_domain

    root, path, payload = saved
    edited = copy.deepcopy(payload)
    edited["raw_loop_model"]["metadata"]["complex_mass_scheme"]["ones"].append("ee")
    target = root / "order-ee.json"
    target.write_text(json.dumps(edited))
    cards = {
        "edited": _card(root / "order-edited", target, PROCESS, '"QED"', fixed=WIDTHS),
        "genuine": _card(root / "order-genuine", path, PROCESS, '"QED"', fixed=WIDTHS),
    }
    fresh = {label: _fresh(card) for label, card in cards.items()}
    assert fresh == {"edited": (KEY,), "genuine": (KEY,)}
    for order in (("edited", "genuine"), ("genuine", "edited")):
        model_domain._FAMILY.clear()
        found = {label: _decision(cards[label]) for label in order}
        assert found == fresh, order
