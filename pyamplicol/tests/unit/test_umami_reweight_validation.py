# SPDX-License-Identifier: 0BSD
"""Crafted UMAMI metadata must not reach the reweight provider data."""

from __future__ import annotations

import copy
import itertools
import json
import operator
import random
from array import array
from pathlib import Path

import numpy as np
import pytest

from pyamplicol.artifacts.umami_reweight import (
    SwitchTargetTable,
    _flow_key,
    _flow_rows,
    _renumbered_tags,
    _target_crossing,
    lc_semantics,
    load_umami_metadata,
    reweight_tables,
    switch_catalogue,
    write_reweight_provider,
    write_switch_sidecar,
)
from pyamplicol.artifacts.umami_reweight_data import (
    decode_reweight_data,
    encode_reweight_data,
)


def _process(identifier="proc"):
    return {
        "id": identifier,
        "pdgs": [21, 21, 21, 21],
        "alpha_s_parameter": "aS",
        "helicity_ids": ["h0"],
    }


def _document(provider_id="p0", permutation=(0, 1, 2, 3), process_index=0):
    return {
        "kind": "pyamplicol-umami-metadata",
        "schema_version": 4,
        "provider": {
            "id": provider_id,
            "particle_count": 4,
            "color_accuracy": "lc",
            "artifact_id": "a",
        },
        "runtime_processes": [_process()],
        "helicities": [[1, 1, 1, 1]],
        "channels": [
            {
                "processes": [
                    {
                        "runtime": {
                            "process_index": process_index,
                            "permutation": list(permutation),
                            "helicity_export": [0],
                        }
                    }
                ]
            }
        ],
    }


def _write(artifact: Path, document) -> Path:
    root = artifact / "API" / "umami"
    root.mkdir(parents=True)
    (root / "metadata.json").write_text(json.dumps(document), encoding="utf-8")
    return artifact


def test_valid_metadata_gives_tables():
    tables = reweight_tables(_document(), [_document()], "lc", "full")
    (row,) = tables.channels[0]
    assert row.permutation == (0, 1, 2, 3) and row.target_permutation is None
    # without a denominator artifact the denominator is the reference
    assert row.denominator_process is None and not tables.denominator_processes
    assert tables.provider.denominator_artifact is None


def test_denominator_artifact_gives_tables():
    denominator = _document()
    denominator["provider"]["artifact_id"] = "u"
    denominator["runtime_processes"][0]["helicity_ids"] = ["h1", "h0"]
    tables = reweight_tables(
        _document(), [_document()], "lc", "full",
        denominators=[denominator], denominator_path="lc_all_flows",
    )
    (row,) = tables.channels[0]
    # the reference's own process: its permutation, the helicity matched by id
    assert row.denominator_process == 0 and row.denominator_permutation is None
    assert row.denominator_helicity == (1,) and row.denominator_factor == 1.0
    assert [p.key for p in tables.denominator_processes] == ["proc"]
    assert tables.provider.denominator_artifact == "lc_all_flows"
    assert tables.provider.denominator_artifact_id == "u"
    decoded = decode_reweight_data(encode_reweight_data(tables))
    assert decoded.channels == tables.channels
    assert decoded.denominator_processes == tables.denominator_processes
    assert decoded.provider == tables.provider


def test_denominator_needs_every_helicity():
    denominator = _document()
    denominator["runtime_processes"][0]["helicity_ids"] = ["other"]
    with pytest.raises(ValueError, match="misses a helicity"):
        reweight_tables(
            _document(), [_document()], "lc", "full",
            denominators=[denominator], denominator_path="lc_all_flows",
        )


def test_denominator_needs_its_path():
    with pytest.raises(ValueError, match="both"):
        reweight_tables(_document(), [_document()], "lc", "full", denominators=[])


def test_denominator_cannot_have_unions():
    denominator = _document()
    denominator["channels"][0]["processes"][0]["members"] = [
        {"pdgs": [21] * 4, "runtime": {"process_index": 0, "assignment": 0}}
    ]
    with pytest.raises(ValueError, match="flavour unions"):
        reweight_tables(
            _document(), [_document()], "lc", "full",
            denominators=[denominator], denominator_path="lc_all_flows",
        )


@pytest.mark.parametrize(
    "document",
    [
        _document(permutation=(0, 1, 2, "3}; void f(void) {}")),
        _document(permutation=(0, 1, 2, True)),
        _document(process_index="0"),
    ],
)
def test_non_integer_metadata_is_rejected(document):
    with pytest.raises(ValueError, match="integer"):
        reweight_tables(document, [_document()], "lc", "full")


def test_provider_id_is_validated(tmp_path):
    lc = _write(tmp_path / "lc", _document(provider_id="$(shell touch PWNED)"))
    full = _write(tmp_path / "full", _document())
    with pytest.raises(ValueError, match="provider id"):
        write_reweight_provider(lc, full, tmp_path / "out")
    assert not (tmp_path / "out" / "providers.mk").exists()


def test_metadata_path_stays_in_artifact(tmp_path):
    (tmp_path / "secret.json").write_text("{}", encoding="utf-8")
    index = {
        "kind": "pyamplicol-umami-provider-index",
        "providers": [{"id": "p0", "metadata": "../../../secret.json"}],
    }
    artifact = _write(tmp_path / "lc", index)
    with pytest.raises(ValueError, match="leaves"):
        load_umami_metadata(artifact)


_EFFECTIVE = """
[model]
source = "{source}"
simplify = true

[process]
entries = []
flavor_unions = {unions}
selected_color_sector_ids = {sectors}

[process.max_coupling_orders]
QED = {qed}

[color]
accuracy = "{accuracy}"
graded = false

[generation]
particle_veto = []
selector_only_full_colour = {selector}
"""


def _semantic_artifact(path: Path, accuracy: str, **changes) -> Path:
    """artifact.json and config/effective.toml of an artifact (no processes)."""
    values = dict(
        source=f"/tmp/{accuracy}.pack", unions="true", sectors="[]", qed=0,
        accuracy=accuracy, selector="true" if accuracy == "full" else "false",
        sha="m" * 64,
    )
    values.update(changes)
    (path / "config").mkdir(parents=True)
    (path / "config" / "effective.toml").write_text(
        _EFFECTIVE.format(**values), encoding="utf-8"
    )
    manifest = {
        "configuration": {"effective_path": "config/effective.toml"},
        "model": {"content_sha256": values["sha"], "name": "sm", "restriction": None},
    }
    (path / "artifact.json").write_text(json.dumps(manifest), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("changes", "equal"),
    [
        ({}, True),
        # representation and colour settings only
        ({"unions": "false", "source": "/elsewhere.pack"}, True),
        ({"qed": 2}, False),
        ({"sha": "n" * 64}, False),
        ({"sectors": "[\"s1\"]"}, False),
    ],
)
def test_lc_semantics_ignore_only_colour_and_representation(tmp_path, changes, equal):
    reference = lc_semantics(_semantic_artifact(tmp_path / "lc", "lc"))
    target = lc_semantics(_semantic_artifact(tmp_path / "full", "full", **changes))
    assert reference is not None
    assert (reference == target) is equal
    assert lc_semantics(tmp_path / "missing") is None


def _covered(document, color="complete", helicities="complete", power=2):
    process = document["runtime_processes"][0]
    process["coverage"] = {"color": color, "helicities": helicities}
    process["alpha_s_power"] = power
    process["parameters"] = [{"name": "aS", "default_real": 0.118}]
    return document


@pytest.mark.parametrize(
    ("target", "certified"),
    [
        ({}, True),
        ({"power": 3}, False),
        ({"helicities": "selected"}, False),
    ],
)
def test_lc_from_fc_certification_needs_equivalent_processes(target, certified):
    reference = _covered(_document())
    tables = reweight_tables(
        reference, [_covered(_document(), **target)], "lc", "full",
        artifacts_lc_equivalent=True,
    )
    assert tables.provider.lc_from_fc_certified is certified
    # never without equal artifact semantics, nor with selected reference colours
    assert not reweight_tables(
        reference, [_covered(_document())], "lc", "full"
    ).provider.lc_from_fc_certified
    assert not reweight_tables(
        _covered(_document(), color="selected"), [_covered(_document())], "lc", "full",
        artifacts_lc_equivalent=True,
    ).provider.lc_from_fc_certified


def test_lc_from_fc_certification_coexists_with_a_denominator_artifact():
    denominator = _covered(_document())
    denominator["provider"]["artifact_id"] = "u"
    tables = reweight_tables(
        _covered(_document()), [_covered(_document())], "lc", "full",
        artifacts_lc_equivalent=True,
        denominators=[denominator], denominator_path="lc_all_flows",
    )
    assert tables.provider.lc_from_fc_certified
    assert tables.provider.denominator_artifact == "lc_all_flows"
    assert tables.channels[0][0].denominator_process == 0
    decoded = decode_reweight_data(encode_reweight_data(tables))
    assert decoded.provider == tables.provider
    assert decoded.channels == tables.channels
    assert decoded.denominator_processes == tables.denominator_processes


def test_lc_from_fc_certification_needs_the_reference_helicities():
    target = _covered(_document())
    target["runtime_processes"][0]["helicity_ids"] = ["h1"]
    tables = reweight_tables(
        _covered(_document()), [target], "lc", "full", artifacts_lc_equivalent=True
    )
    assert tables.channels[0][0].target_helicity == (-1,)
    assert not tables.provider.lc_from_fc_certified



def _routed_reference(factor):
    """A non-union reference flavour (runtime factor ``factor``) whose process has
    no target of its own: routed to the u g > u g template's assignment 0."""
    reference = _covered(_document())
    reference["schema_version"] = 5
    reference["provider"]["incoming_count"] = 2
    reference["pdg_ids"] = [[2, 21, 2, 21]]
    entry = reference["channels"][0]["processes"][0]
    entry["matrix_elements"] = [{"pdg_ids": 0}]
    entry["runtime"]["factor"] = factor
    target = _document()
    target["runtime_processes"] = [
        {
            **_process("u_g_to_u_g"),
            "pdgs": [2, 21, 2, 21],
            "helicity_ids": ["h:1,1,1,1"],
        }
    ]
    _covered(target)
    target["channels"][0]["processes"][0]["members"] = [
        {
            "process_id": "u_g_to_u_g",
            "pdgs": [2, 21, 2, 21],
            "runtime": {
                "process_index": 0,
                "permutation": [0, 1, 2, 3],
                "factor": 1.0,
                "assignment": 0,
                "assignment_key": "u_g_to_u_g",
            },
        }
    ]
    return reference, target


@pytest.mark.parametrize(("factor", "certified"), [(1.0, True), (0.5, False)])
def test_lc_from_fc_certification_needs_unit_factors_of_routed_references(
    factor, certified
):
    # side 0 never applies the reference factor; the companion's LC carries it
    reference, target = _routed_reference(factor)
    tables = reweight_tables(
        reference, [target], "lc", "full", artifacts_lc_equivalent=True
    )
    (row,) = tables.channels[0]
    assert row.target_permutation is not None and row.target_assignment == 0
    assert tables.provider.lc_from_fc_certified is certified
    # a target of the reference's own process cancels any factor
    plain = _covered(_document())
    plain["channels"][0]["processes"][0]["runtime"]["factor"] = factor
    assert reweight_tables(
        plain, [_covered(_document())], "lc", "full", artifacts_lc_equivalent=True
    ).provider.lc_from_fc_certified


def _switch_reference(rows, masses):
    """A provider of the given flavours (rows in slot order) and leg masses."""
    return {
        "provider": {"incoming_count": 2, "masses": list(masses)},
        "runtime_processes": [
            {"id": f"r{index}", "pdgs": list(row)} for index, row in enumerate(rows)
        ],
        "pdg_ids": [list(row) for row in rows],
        "channels": [],
        "color_flows": [],
    }


TTJ_ROWS = (
    [21, 21, 6, -6, 21], [2, -2, 6, -6, 21], [21, 2, 6, -6, 2], [1, -1, 6, -6, 21]
)


def _moved(catalogue, reference, heavy):
    """Targets and evaluations with a pdg of ``heavy`` outside the massive slots."""
    masses = reference["provider"]["masses"]
    slots = {slot for slot, mass in enumerate(masses) if mass > 0}
    rows = list(catalogue["target_pdgs"])
    for e in catalogue["evaluations"]:
        pdgs = reference["runtime_processes"][e["process"]]["pdgs"]
        rows.append([pdg for _, pdg in sorted(zip(e["legs"], pdgs, strict=True))])
    return [r for r in rows if {s for s, p in enumerate(r) if abs(p) in heavy} - slots]


def test_switch_never_moves_massive_quarks():
    reference = _switch_reference(TTJ_ROWS, [0.0, 0.0, 173.0, 173.0, 0.0])
    catalogue = switch_catalogue(reference, None, 2)
    assert catalogue["target_pdgs"]
    assert _moved(catalogue, reference, {6}) == []
    # one ordering per flavour and beam orientation: no jet slot to exchange with
    assert len(catalogue["orderings"]) == 7


def _arrangement_targets(catalogue):
    """Per arrangement, the targets of its orderings and its weight per pdf pair."""
    targets, totals = {}, {}
    for ordering in catalogue["orderings"]:
        k = ordering["arrangement"]
        if ordering["target"] >= 0:
            pdgs = tuple(catalogue["target_pdgs"][ordering["target"]])
            targets.setdefault(k, set()).add(pdgs)
        key = (k, tuple(ordering["pdf"]))
        totals[key] = totals.get(key, 0.0) + ordering["weight"]
    return targets, totals


@pytest.mark.parametrize(
    ("rows", "masses", "lines"),
    [
        # a conjugated flavour has t~ t in the slots of t t~
        ((*TTJ_ROWS, [-2, 2, -6, 6, 21]), [0.0, 0.0, 173.0, 173.0, 0.0], 2),
        # charged leptons (fixed, massless) of a conjugated flavour
        (([2, -2, 11, -11, 21], [21, 2, 11, -11, 2], [-2, 2, -11, 11, 21]), [0] * 5, 1),
    ],
)
def test_switch_keeps_the_event_arrangement_of_non_partons(rows, masses, lines):
    slots = (2, 3)
    reference = _switch_reference(rows, masses)
    catalogue = switch_catalogue(reference, None, lines)
    assert catalogue["arrangement_count"] == 2
    targets, totals = _arrangement_targets(catalogue)
    for index, row in enumerate(rows):
        k = catalogue["row_arrangements"][index]
        # every target of the event's arrangement has its particles where it has them
        assert targets[k]
        assert {tuple(t[s] for s in slots) for t in targets[k]} == {
            tuple(row[s] for s in slots)
        }
    for k in range(2):
        evaluations = {
            o["evaluation"] for o in catalogue["orderings"] if o["arrangement"] == k
        }
        row = rows[catalogue["row_arrangements"].index(k)]
        expected = {tuple(row[s] for s in slots)}
        for e in evaluations:
            e = catalogue["evaluations"][e]
            pdgs = reference["runtime_processes"][e["process"]]["pdgs"]
            at = dict(zip(e["legs"], pdgs, strict=True))
            assert {tuple(at[s] for s in slots)} == expected
    # each flavour and beam orientation keeps its weight in every arrangement
    assert totals == pytest.approx(dict.fromkeys(totals, 1.0))


def test_switch_of_one_arrangement_has_one_table():
    reference = _switch_reference(TTJ_ROWS, [0.0, 0.0, 173.0, 173.0, 0.0])
    catalogue = switch_catalogue(reference, None, 2)
    assert catalogue["arrangement_count"] == 1
    assert {o["arrangement"] for o in catalogue["orderings"]} == {0}


@pytest.mark.parametrize("b_mass", [0.0, 4.7])
def test_switch_moves_b_quarks_only_when_massless(b_mass):
    rows = ([21, 21, 5, -5, 21], [2, -2, 5, -5, 21], [21, 2, 5, -5, 2])
    reference = _switch_reference(rows, [0.0, 0.0, b_mass, b_mass, 0.0])
    catalogue = switch_catalogue(reference, None, 2)
    if b_mass:
        assert _moved(catalogue, reference, {5}) == []
    else:
        assert any(row[4] in (5, -5) for row in catalogue["target_pdgs"])


def test_switch_rejects_partons_with_massless_and_massive_slots():
    reference = _switch_reference(
        ([21, 21, 5, -5, 21], [21, 21, 21, 5, -5]), [0.0, 0.0, 4.7, 4.7, 0.0]
    )
    with pytest.raises(ValueError, match="massless and massive slots"):
        switch_catalogue(reference, None, 2)


@pytest.mark.parametrize(
    ("version", "signs", "message"),
    [
        (3, None, "unsupported UMAMI metadata schema version 3"),
        (None, None, "unsupported UMAMI metadata schema version None"),
        (4, [-1, 1, 1, -1], "schema 4 cannot carry momentum signs"),
        (5, [-1, 1, 1, -1], None),
        (5, None, None),
    ],
)
def test_metadata_schema_versions(tmp_path, version, signs, message):
    document = _document()
    if version is None:
        del document["schema_version"]
    else:
        document["schema_version"] = version
    if signs is not None:
        document["channels"][0]["processes"][0]["runtime"]["momentum_signs"] = signs
    artifact = _write(tmp_path / "a", document)
    if message is None:
        assert load_umami_metadata(artifact) == [document]
    else:
        with pytest.raises(ValueError, match=message):
            load_umami_metadata(artifact)


def test_crossed_target_signs_come_from_its_exported_helicities():
    """A crossed target member's rho is read back from its helicity export, where
    the UMAMI writer applied it: exported[permutation[r]] = rho_r * lambda_r."""
    sigma, rho = (1, -1, -1, 1), (1, -1, 1, 1)
    permutation = (0, 2, 1, 3)
    values = ((1, -1, 1, 1), (-1, 1, -1, 1))
    exported = []
    for helicity in values:
        vector = [0] * 4
        for r, leg in enumerate(permutation):
            vector[leg] = rho[r] * helicity[r]
        exported.append(vector)
    document = {
        "schema_version": 6,
        "runtime_processes": [
            {"helicity_ids": ["h:" + ",".join(f"{v:+d}" for v in h) for h in values]}
        ],
        "helicities": exported,
        "helicity_exports": [[0, 1]],
    }
    runtime = {
        "process_index": 0,
        "permutation": list(permutation),
        "momentum_signs": list(sigma),
        "helicity_export": 0,
        "assignment_key": "x",
    }
    assert _target_crossing(document, runtime) == (sigma, rho)
    assert _target_crossing(document, {**runtime, "momentum_signs": None}) is None
    # a flipped helicity on an uncrossed slot is inconsistent
    document["helicities"][1] = [-v for v in exported[1]]
    with pytest.raises(ValueError, match="no consistent helicity signs"):
        _target_crossing(document, runtime)


def _crossed_reference(signs):
    """A union reference whose flavour is assignment 1 with momentum signs, and a
    full-colour target of the member's own process."""
    reference = _document()
    reference["schema_version"] = 5
    reference["provider"]["incoming_count"] = 2
    reference["pdg_ids"] = [[2, 21, 2, 21]]
    entry = reference["channels"][0]["processes"][0]
    entry["matrix_elements"] = [{"pdg_ids": 0}]
    entry["runtime"].update(
        assignment=1, assignment_key="u_g_to_u_g", momentum_signs=signs
    )
    target = _document()
    target["runtime_processes"] = [
        {
            **_process("u_g_to_u_g"),
            "pdgs": [2, 21, 2, 21],
            "helicity_ids": ["h:1,1,1,1"],
        }
    ]
    target["channels"][0]["processes"][0]["members"] = [
        {
            "process_id": "u_g_to_u_g",
            "pdgs": [2, 21, 2, 21],
            "runtime": {"process_index": 0, "permutation": [0, 1, 2, 3], "factor": 1.0},
        }
    ]
    return reference, target


def test_crossed_reference_rows_carry_their_signs():
    reference, target = _crossed_reference([1, -1, -1, 1])
    (row,) = reweight_tables(reference, [target], "lc", "full").channels[0]
    assert row.reference_signs == (1, -1, -1, 1)
    assert (row.reference_process, row.target_process) == (0, 0)
    assert (row.reference_assignment, row.assignment_key) == (1, "u_g_to_u_g")
    assert row.target_permutation is not None and row.target_signs is None
    assert (row.target_factor, row.target_assignment, row.target_assignment_key) == (
        1.0, -1, None
    )
    # uncrossed rows: no signs on either side
    (plain,) = reweight_tables(_document(), [_document()], "lc", "full").channels[0]
    assert plain.reference_signs is None and plain.target_signs is None
    for signs in ([1, -1, 2, 1], [1, -1, True, 1]):
        bad, _ = _crossed_reference(signs)
        with pytest.raises(ValueError, match=r"momentum signs|integer"):
            reweight_tables(bad, [target], "lc", "full")


def test_crossed_reference_rows_route_their_denominator():
    # a union member's denominator is its flavour's process, routed without signs
    reference, target = _crossed_reference([1, -1, -1, 1])
    denominator = copy.deepcopy(target)
    denominator["provider"]["artifact_id"] = "u"
    denominator["channels"][0]["processes"][0]["members"][0]["runtime"]["factor"] = 2.0
    tables = reweight_tables(
        reference, [target], "lc", "full",
        denominators=[denominator], denominator_path="lc_all_flows",
    )
    (row,) = tables.channels[0]
    assert row.denominator_process == 0 and row.denominator_factor == 2.0
    assert row.denominator_permutation == row.target_permutation is not None
    assert row.denominator_helicity == (0,)
    assert [p.key for p in tables.denominator_processes] == ["u_g_to_u_g"]
    decoded = decode_reweight_data(encode_reweight_data(tables))
    assert decoded.channels == tables.channels
    assert decoded.denominator_processes == tables.denominator_processes
    assert decoded.provider == tables.provider


def test_canonical_legs_keep_crossed_slots():
    from pyamplicol.artifacts.umami_reweight import _canonical_legs

    # identical outgoing gluons are sorted, a crossed one (incoming slot 1) is not
    assert _canonical_legs([2, -2, 21, 21], [0, 1, 3, 2], 2) == (0, 1, 2, 3)
    assert _canonical_legs([2, 2, 21, 21], [0, 3, 2, 1], 2) == (0, 3, 2, 1)
    assert _canonical_legs([2, 2, 21, 21, 21], [0, 4, 3, 1, 2], 2) == (0, 4, 2, 1, 3)
    # a template-initial slot reading an outgoing gluon joins the outgoing ones
    assert _canonical_legs([21, 2, 21, 2, 21], [4, 1, 2, 3, 0], 2) == (2, 1, 4, 3, 0)


def _record(identifier, pdgs, permutation, signs=None, rho=None):
    record = {
        "process_id": identifier,
        "pdgs": list(pdgs),
        "initial_count": 2,
        "permutation": list(permutation),
        "conjugated": False,
        "factor": {"numerator": 1, "denominator": 1},
    }
    if signs is not None:
        record.update(
            flavour_union_patterns=[0],
            flavour_union_pattern_signs=[1],
            crossing_momentum_signs=list(signs),
        )
        if rho is not None:
            record["crossing_helicity_signs"] = list(rho)
    return record


def _crossed_groups(signs=(1, -1, -1, 1), rho=(1, -1, 1, 1)):
    # template u u~ > g g; crossed member u g > u g (slots 1 and 2 cross)
    return {
        "groups": [
            {
                "representative": {"process_id": "r0"},
                "members": [
                    _record("r0", [2, -2, 21, 21], [0, 1, 2, 3]),
                    _record("u_g_to_u_g", [2, 21, 2, 21], [0, 2, 1, 3], signs, rho),
                ],
            }
        ]
    }


def test_switch_evaluations_of_crossed_members_carry_their_signs():
    reference = _switch_reference(([2, -2, 21, 21], [2, 21, 2, 21]), [0.0] * 4)
    reference["runtime_processes"] = reference["runtime_processes"][:1]
    catalogue = switch_catalogue(reference, _crossed_groups(), 1)
    crossed = [e for e in catalogue["evaluations"] if e["assignment"] == 1]
    plain = [e for e in catalogue["evaluations"] if e["assignment"] == 0]
    assert crossed and plain
    assert all("signs" not in e for e in plain)
    for evaluation in crossed:
        legs = evaluation["legs"]
        assert evaluation["signs"] == [
            -1 if (r < 2) != (slot < 2) else 1 for r, slot in enumerate(legs)
        ]
        assert evaluation["signs"] == [1, -1, -1, 1]
        assert evaluation["helicity_signs"] == [1, -1, 1, 1]
    # one native call per crossing: never a crossed and an uncrossed request together
    for call in catalogue["calls"]:
        kinds = {
            tuple(catalogue["evaluations"][e].get("signs") or ())
            for e in call["evaluations"]
        }
        assert len(kinds) == 1
    from pyamplicol.artifacts.umami_reweight import _switch_rows

    reference["helicities"] = [[1, 1, 1, 1]]
    rows = _switch_rows(reference, catalogue, lambda *_: (0, None, 1.0, -1, None, None))
    index = catalogue["evaluations"].index(crossed[0])
    assert rows.evaluations[index].signs == (1, -1, -1, 1)
    assert rows.evaluations[index].helicity_signs == (1, -1, 1, 1)
    assert any(
        e.assignment_key == "r0" and e.signs is None and e.helicity_signs is None
        for e in rows.evaluations
    )


@pytest.mark.parametrize(
    ("signs", "rho"),
    [
        ((1, 1, -1, 1), (1, 1, 1, 1)),
        ((1, -1, -1, 1), (1, -1, 1, -1)),
        ((1, -1, -1, 1), None),
    ],
)
def test_switch_refuses_inconsistent_crossings(signs, rho):
    reference = _switch_reference(([2, -2, 21, 21], [2, 21, 2, 21]), [0.0] * 4)
    reference["runtime_processes"] = reference["runtime_processes"][:1]
    with pytest.raises(ValueError, match="inconsistent crossing signs"):
        switch_catalogue(reference, _crossed_groups(signs, rho), 1)


@pytest.mark.parametrize("count", [0, 1, 30_000])
def test_switch_sidecar_has_the_bytes_of_json_dumps(tmp_path, count):
    # chunked writing over several chunks, negative pdg ids, an empty table
    width = 5
    pdgs = [[21, -2, 2 + k % 3, -(k % 4) - 1, 21] for k in range(count)]
    flows = [[[501 + k % 7, 0], [0, 502], [503, 501], [0, 0], [502, 503]]
             for k in range(count // 2)]
    targets = SwitchTargetTable(
        array("i"), array("i"), [], array("i", [v for row in pdgs for v in row]), width
    )
    catalogue = {
        "switch_lines": 3,
        "target_table": targets,
        "color_flow_table": array("i", [t for f in flows for p in f for t in p]),
    }
    path = tmp_path / "flavor_switch_p0.json"
    write_switch_sidecar(path, catalogue, 17)
    expected = {"switch_lines": 3, "targets": pdgs}
    expected.update(color_flow_offset=17, color_flows=flows)
    assert path.read_text() == json.dumps(expected)


def test_switch_catalogue_rows_view_its_tables():
    reference = _switch_reference(TTJ_ROWS, [0.0, 0.0, 173.0, 173.0, 0.0])
    catalogue = switch_catalogue(reference, None, 2)
    table, rows = catalogue["ordering_table"], catalogue["orderings"]
    assert len(rows) == len(table.evaluation) == 7
    assert rows[-1] == rows[6] and rows[1:3] == [rows[1], rows[2]]
    assert [o["target"] for o in rows] == list(table.target)
    with pytest.raises(IndexError):
        rows[7]
    targets = catalogue["target_table"]
    assert catalogue["target_pdgs"] == [
        list(targets.pdgs[k * 5:(k + 1) * 5]) for k in range(len(targets.evaluation))
    ]


def _slot_pdgs(reference, evaluation):
    pdgs = reference["runtime_processes"][evaluation["process"]]["pdgs"]
    return tuple(pdg for _, pdg in sorted(zip(evaluation["legs"], pdgs, strict=True)))


def _conjugate(pdgs):
    return tuple(p if p == 21 else -p for p in pdgs)


@pytest.mark.parametrize("power", [2, 1, None])
def test_switch_shares_charge_conjugate_totals_of_pure_qcd(monkeypatch, power):
    import pyamplicol.artifacts.umami_reweight as module

    rows = ([21, 21, 21, 21], [2, -2, 21, 21], [2, -2, 1, -1], [1, 2, 1, 2])
    reference = _switch_reference(rows, [0.0] * 4)
    for process in reference["runtime_processes"]:
        process["alpha_s_power"] = power
    monkeypatch.setattr(module, "SWITCH_C_DEDUP", False)
    old = switch_catalogue(reference, None, 2)
    monkeypatch.setattr(module, "SWITCH_C_DEDUP", True)
    new = switch_catalogue(reference, None, 2)
    if power != 2:
        # not proven pure QCD (an electroweak coupling or no proof): unchanged
        assert new["calls"] == old["calls"]
        assert new["ordering_table"] == old["ordering_table"]
        return
    assert len(new["calls"]) < len(old["calls"])
    # every evaluation stays for the targets, which keep their own
    assert new["evaluations"] == old["evaluations"]
    assert list(new["targets"]) == list(old["targets"])
    assert list(new["target_pdgs"]) == list(old["target_pdgs"])
    written = {e for call in new["calls"] for e in call["evaluations"]}
    assert written == set(new["ordering_table"].evaluation)
    shared = 0
    for before, after in zip(old["orderings"], new["orderings"], strict=True):
        assert {**before, "evaluation": 0} == {**after, "evaluation": 0}
        own = _slot_pdgs(reference, old["evaluations"][before["evaluation"]])
        read = _slot_pdgs(reference, new["evaluations"][after["evaluation"]])
        # the total of the flavour or of its charge conjugate in the same slots
        assert read in (own, _conjugate(own))
        shared += read != own
    assert shared


@pytest.mark.parametrize("width", [None, {"lhablock": "DECAY", "lhacode": [6]},
                                   {"name": "particle.6.width"}])
def test_charge_conjugate_totals_cross_arrangements_without_a_width(
    monkeypatch, width
):
    import pyamplicol.artifacts.umami_reweight as module

    # t and t~ swap slots under C: the pairs join different arrangements
    rows = ([21, 21, 6, -6, 21, 21], [21, 21, -6, 6, 21, 21],
            [2, -2, 6, -6, 21, 21], [2, -2, -6, 6, 21, 21],
            [21, 21, 6, -6, 2, -2], [21, 21, -6, 6, 2, -2])
    reference = _switch_reference(rows, [0.0, 0.0, 173.0, 173.0, 0.0, 0.0])
    for process in reference["runtime_processes"]:
        process["alpha_s_power"] = 4
        process["parameters"] = [{"name": "MT"}]
        if width is not None:
            process["parameters"].append({"name": "WT", **width})
    monkeypatch.setattr(module, "SWITCH_C_DEDUP", False)
    old = switch_catalogue(reference, None, 2)
    monkeypatch.setattr(module, "SWITCH_C_DEDUP", True)
    new = switch_catalogue(reference, None, 2)
    if width is not None:
        # a top width breaks the symmetry of the leading colour: unchanged
        assert new["calls"] == old["calls"]
        assert new["ordering_table"] == old["ordering_table"]
        return
    assert len(new["calls"]) < len(old["calls"])
    arrangements: dict[int, set[int]] = {}
    for row in old["orderings"]:
        arrangements.setdefault(row["evaluation"], set()).add(row["arrangement"])
    crossing = 0
    for before, after in zip(old["orderings"], new["orderings"], strict=True):
        own = _slot_pdgs(reference, old["evaluations"][before["evaluation"]])
        read = _slot_pdgs(reference, new["evaluations"][after["evaluation"]])
        assert read in (own, _conjugate(own))
        crossing += before["arrangement"] not in arrangements[after["evaluation"]]
    assert crossing


def _union_calls(described, conjugated=None):
    from pyamplicol.artifacts.umami_reweight import _switch_calls

    # one template-class value per assignment (distinct factors: distinct entries)
    member_ids = {
        (0, a): (f"m{a}", (("template",), (), a, 1)) for _, a, *_ in described
    }
    tables = {0: ([[(1, 0)]], {((1, 0),): 0})}
    return _switch_calls(
        described, range(len(described)), lambda _: ("key",), tables, member_ids, 2,
        conjugated,
    )


def test_switch_calls_take_an_uncrossed_legs_source():
    # template u u~ > g g: assignment 1 crosses slots 1 and 2, assignment 2 does not
    crossed = (0, 1, (0, 2, 1, 3), "m1", (1, -1, 1, 1))
    plain = (0, 2, (0, 1, 2, 3), "m2", None)
    (call,) = _union_calls([crossed, plain])
    # the C code gathers legs and signs at evaluations[0]: the uncrossed one
    assert call["evaluations"] == [1, 0]
    assert call["legs"] == [0, 1, 2, 3]
    assert call["assignments"] == [2, 1] and call["entries"] == [0, 1]
    # the crossed request moves slots 1 and 2 across sides onto the call's crossing
    assert call["permutations"] == [[0, 1, 2, 3], [0, 2, 1, 3]]
    # all crossed: the first one is the source
    other = (0, 3, (2, 0, 1, 3), "m3", (-1, 1, 1, 1))
    (call,) = _union_calls([crossed, other])
    assert call["evaluations"] == [0, 1] and call["legs"] == [0, 2, 1, 3]


def test_switch_calls_never_cross_a_conjugated_assignment():
    crossed = (0, 1, (0, 2, 1, 3), "m1", (1, -1, 1, 1))
    other = (0, 2, (2, 0, 1, 3), "m2", (-1, 1, 1, 1))
    _union_calls([crossed, other], {(0, 1): False, (0, 2): False})
    with pytest.raises(AssertionError, match="conjugated assignment 2"):
        _union_calls([crossed, other], {(0, 1): False, (0, 2): True})
    # an uncrossed source keeps a conjugated request uncrossed
    plain = (0, 3, (0, 1, 2, 3), "m3", None)
    (call,) = _union_calls([crossed, plain], {(0, 1): False, (0, 3): True})
    assert call["evaluations"][0] == 1


def _cross_side_union():
    # template d d~ > d d~; s~ c~ > s~ c~ crosses slots 0 and 2 (s line on (1, 0))
    member = _record(
        "s~_c~_to_s~_c~", [-3, -4, -3, -4], [2, 0, 1, 3], (-1, 1, -1, 1), (-1, 1, -1, 1)
    )
    groups = {"groups": [{
        "representative": {"process_id": "r0"},
        "flavour_union_pattern_pairs": [[[1, 0], [2, 3]], [[1, 3], [2, 0]]],
        "members": [_record("r0", [1, -1, 1, -1], [0, 1, 2, 3]), member],
    }]}
    groups["groups"][0]["members"][0]["flavour_union_patterns"] = [0, 1]
    groups["groups"][0]["members"][0]["flavour_union_pattern_signs"] = [1, 1]
    reference = _switch_reference(([1, -1, 1, -1], [-3, -4, -3, -4]), [0.0] * 4)
    reference["runtime_processes"] = reference["runtime_processes"][:1]
    return reference, groups


@pytest.mark.parametrize("supported", [True, False])
def test_switch_calls_span_template_sides_with_cross_side_relabelling(
    monkeypatch, supported
):
    import pyamplicol.artifacts.umami_reweight as module

    reference, groups = _cross_side_union()
    if not supported:
        # an older core: same-side relabellings only (template-side call key)
        monkeypatch.setattr(module, "runtime_capabilities", lambda: frozenset())
    catalogue = switch_catalogue(reference, groups, 1)
    monkeypatch.setattr(module, "SWITCH_CROSS_SIDE", False)
    old = switch_catalogue(reference, groups, 1)
    assert catalogue["evaluations"] == old["evaluations"]
    assert catalogue["ordering_table"] == old["ordering_table"]
    moves = [
        p for call in catalogue["calls"] for p in call["permutations"] or ()
        if any((r < 2) != (image < 2) for r, image in enumerate(p))
    ]
    if not supported:
        assert catalogue["calls"] == old["calls"] and not moves
        return
    # the two final orders of s~ c~ share a call: d in <-> d~ out (slots 0 and 3)
    assert len(catalogue["calls"]) < len(old["calls"])
    assert [3, 1, 2, 0] in moves
    for call in catalogue["calls"]:
        first = catalogue["evaluations"][call["evaluations"][0]]
        assert call["legs"] == first["legs"]


def test_switch_calls_count_the_ids_the_core_derives():
    crossed = (0, 1, (0, 2, 1, 3), "m1", (1, -1, 1, 1))
    plain = (0, 2, (0, 1, 2, 3), "m2", None)
    from pyamplicol.artifacts.umami_reweight import _switch_calls

    member_ids = {(0, a): (f"m{a}", (("template",), (), a, 1)) for a in (1, 2)}
    tables = {0: ([[(1, 0)]], {((1, 0),): 0})}
    derived: dict[int, set[tuple]] = {}
    _switch_calls([crossed, plain], range(2), lambda _: ("key",), tables, member_ids,
                  2, None, derived)
    # the identity request keeps its id; the crossed one moves onto the call's crossing
    assert derived == {0: {(1, (False,) * 4, ("template",))}}


def test_relabel_cap_is_the_linked_cores():
    import pyamplicol.artifacts.umami_reweight as module

    try:
        from pyamplicol import _rusticol
    except ImportError:
        _rusticol = None
    # no extension, or one without the export (an older core): the old cap 4096
    assert getattr(_rusticol, "MAX_RELABELLED_ASSIGNMENTS", 4096) == (
        module.MAX_RELABELLED_ASSIGNMENTS
    )


def test_switch_calls_keep_the_side_key_past_the_relabel_cap(monkeypatch):
    import pyamplicol.artifacts.umami_reweight as module

    reference, groups = _cross_side_union()
    monkeypatch.setattr(module, "SWITCH_CROSS_SIDE", False)
    old = switch_catalogue(reference, groups, 1)
    monkeypatch.setattr(module, "SWITCH_CROSS_SIDE", True)
    assert switch_catalogue(reference, groups, 1)["calls"] != old["calls"]
    # no cross-side id fits: the template falls back to the per-side calls
    monkeypatch.setattr(module, "MAX_RELABELLED_ASSIGNMENTS", 0)
    capped = switch_catalogue(reference, groups, 1)
    assert capped["calls"] == old["calls"]
    assert capped["ordering_table"] == old["ordering_table"]
    # still too many after the fallback: refused at generation
    real = module._switch_calls

    def padded(*args):
        calls = real(*args)
        args[-1].setdefault(0, set()).add(("same-side id",))
        return calls

    monkeypatch.setattr(module, "_switch_calls", padded)
    with pytest.raises(ValueError, match="1 relabelled assignments"):
        switch_catalogue(reference, groups, 1)


def test_switch_colour_renumbering_matches_the_per_flow_loop():
    # the per-flow loop it replaced; tags past int16 take the int32 flow keys
    rng = random.Random(1)
    widths = set()
    for trial in range(300):
        n, count = rng.randint(3, 9), rng.randint(1, 60)
        rows = []
        for _ in range(count):
            tags = [0] * (2 * n)
            slots = list(range(2 * n))
            rng.shuffle(slots)
            big = 40000 if rng.random() < 0.1 else 0
            for i in range(0, 2 * rng.randint(0, n), 2):
                tags[slots[i]] = tags[slots[i + 1]] = 501 + i + big
            rows.append((*tags, 0))
        if rng.random() < 0.3:
            rows += rows[: count // 2]
        source = [rng.randrange(2 * n + 1) for _ in range(2 * n)]
        gather = operator.itemgetter(*source)
        found = []
        for k, tags in enumerate(rows):
            slot_tags = gather(tags)
            names = dict(zip(dict.fromkeys((0, *slot_tags)), itertools.count()))
            found.append((tuple(map(names.__getitem__, slot_tags)), k, slot_tags))
        found.sort()
        expected = [(k, _flow_key(t), list(t)) for _, k, t in found]
        matrix = np.array(rows, dtype=np.int32)[:, source]
        order = np.lexsort(_renumbered_tags(matrix)[:, ::-1].T)
        flows = zip(order, _flow_rows(matrix, order), strict=True)
        got = [(int(k), key, tags()) for k, (key, tags) in flows]
        assert got == expected, trial
        widths.update(len(key) // (2 * n) for _, key, _ in got)
    assert widths == {2, 4}
