# SPDX-License-Identifier: 0BSD
"""The model domain of the complex-mass scheme with a massive b.

The five-flavour electroweak models loop_qcd_qed_sm and loop_qcd_qed_sm_Gmu
(their recorded copies) are not valid with a massive b in the complex-mass
scheme in their electroweak counterterms (the models' author, UFOmodeldb
issue 2; measured: u d~ > t b~ [QED] at MB = 4.5 is 17 to 56 % off Recola
2.3.0 in the finite part, linearly in the widths). ``cms-five-flavour-massive-b``
refuses exactly the evaluations whose own counterterm content uses those
counterterms (``massive_b_guard``), decided by generation, the dry run and the
live slice on the same content (``loops.v2.assemble.request_counterterm_content``):

* the model: one of the recorded copies by its executed declarations
  (``family_fingerprint``), recognised in the source model and in any
  complex-mass model derived from it by fixed structural rules on the
  declarations (``TransformShape``; no stored record of the transform is
  read), display-only attributes (TeX names, line styles) ignored; anything
  else is outside the domain and is never evaluated by this guard;
* the scheme: the complex-mass record of the model's source options;
* the content: the counterterm rules the request's CT program evaluates and
  its external field insertions, whose couplings and coefficients bind
  (``content_binding``, closed over the declarations and helper bodies) a
  counterterm parameter of the affected set: those the model's electroweak
  counterterms bind and no strong one does (``affected_parameters``, from the
  declarations alone);
* the bottom mass: the mass parameter of the PDG 5 particle at the values the
  evaluation uses (``bottom_mass``), each value text read by the scalar front
  end's own lowering (``scalar_frontend.external_number``).

A helper without a complex-mass continuation (``B0F``) is refused
(``cms-model-helper``) when the same content reaches it
(``require_complex_mass_helpers_used``).
"""

from __future__ import annotations

import hashlib
import json
import tokenize
from collections.abc import Callable, Iterable, Mapping
from functools import cached_property
from typing import Any, NamedTuple

# The display-only fields of a UFO record: the lowering never reads them.
DISPLAY_FIELDS = frozenset({"texname", "antitexname", "line"})
# Provenance records of the loader and the transforms (not executed).
PROVENANCE_FIELDS = frozenset({"value_source", "expression_source"})

# The family fingerprints (``family_fingerprint``) of the recorded copies of
# the five-flavour electroweak models, the same twelve sources whose sheet
# certificates ``shipped_profiles.REAL_MASS_PRINCIPAL_CERTIFICATES`` records
# (the shipped copies, the same with the CKM21 fix
# loop-qcd-qed-sm-ckm21-goldstone-axial-v1 alone, the same without it,
# UFOmodeldb 60ee58bb and 6ca4b120, MG5_aMC's downloads).
FIVE_FLAVOUR_FAMILY: frozenset[str] = frozenset(
    {
        # loop_qcd_qed_sm: the shipped copy, the same with the CKM21 fix alone,
        # the same without it, UFOmodeldb 60ee58bb, UFOmodeldb 6ca4b120,
        # MG5_aMC's download.
        "aedd705b421f27a6e4c4dd94e9b5c5a66722b3d215a772165d25b8a81e7f2b3b",
        "1d44b7f2d0e180f16e5d2481389764e458532ac37e1573bb87cad8d9b917219b",
        "976d87410dc314f29938a01468a4153aa62187a3e124e9aaccbb83e72ac7ca2a",
        "7f0ba72cb8e923f103ebe130dbeeeaf9afabe5787ff20afd783d02fe42d3b452",
        "5c6ee821985dc0457193254dc45f3ef21498ec9d983a7e5ec3fae544c3085126",
        "360f5786e3d886bd669ac82210c0a82a5dc39fe7c091d5c3cfcf23b8abe36ed7",
        # loop_qcd_qed_sm_Gmu: the shipped copy, the same with the CKM21 fix
        # alone, the same without it, UFOmodeldb 60ee58bb, UFOmodeldb 6ca4b120,
        # MG5_aMC's download.
        "262a0089e7defb64fa8d1c9a38c4f1a8d65d10b1360294218db6ec5a4f5ed652",
        "ac4f4e12d05d528058cd4a6306903707e7fba6b01d07e76582b9e06e3f1610ba",
        "9901c9068fcfb2fecba6230d29f75684eb3e52c64d830b1bacce97d7a62e651a",
        "e35d2459faac7f7b28805f313846955a49e4e2a6e28bbbcc33bdcc88674169dd",
        "180a47ee2ec71d249029d0818d959b6814db9cc2aecf3c229af95ba3bb4f2612",
        "b50141ada0c3d5c6f69f20f8238b0965b2345adfa8b68975c87860adcaf51fef",
    }
)


def _rename(text: str, inverse: Mapping[str, str]) -> str:
    """``text`` with every name token of ``inverse`` replaced (the complex-mass
    transform's renames undone), every other character kept; a text the
    tokenizer does not read is kept as it is."""

    if not inverse or not any(name in text for name in inverse):
        return text
    try:
        from .model_cms import _rename_expression

        return _rename_expression(text, inverse)
    except (tokenize.TokenError, SyntaxError, IndentationError):
        return text


def _plain(value: Any, inverse: Mapping[str, str]) -> Any:
    if isinstance(value, str):
        return _rename(value, inverse)
    if isinstance(value, Mapping):
        return {
            str(key): _plain(item, inverse)
            for key, item in value.items()
            if key not in DISPLAY_FIELDS and key not in PROVENANCE_FIELDS
        }
    if isinstance(value, (list, tuple)):
        return [_plain(item, inverse) for item in value]
    return value


def family_fingerprint(raw: Any) -> str:
    """``family_payload``'s sha256 (canonical JSON)."""

    return hashlib.sha256(
        json.dumps(
            family_payload(raw),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            default=str,
        ).encode("ascii")
    ).hexdigest()


def _expression_text(fields: Mapping[str, Any]) -> str | None:
    value = fields.get("value")
    if isinstance(value, Mapping) and value.get("kind") == "expression":
        return str(value.get("expression"))
    return None


class TransformShape:
    """What the complex-mass transform's own work looks like in ``raw``'s
    declarations, read by FIXED STRUCTURAL rules on the parameter records
    (never from a record of the transform: ``raw.metadata`` and the
    ``value_source`` provenance are not read):

    * a pole-mass alias is an internal parameter ``CMASS_<M>`` whose value is
      exactly ``model_cms.pole_mass_expression(M, W)`` with ``M`` a real
      external parameter and ``W`` an external parameter (its width);
    * a line mass is an internal parameter ``LMASS_<M>`` whose value is
      exactly ``M``, a real external parameter.

    ``inverse`` maps each alias to the mass it renames, ``widths`` holds the
    ``W`` of the aliases."""

    def __init__(self, raw: Any):
        from .model_cms import CMASS_PREFIX, LINE_MASS_PREFIX, pole_mass_expression

        records = raw.collections.get("parameters", ())
        external = {
            str(r["name"]): r["fields"]
            for r in records
            if r["fields"].get("nature") == "external"
        }
        real = {name for name, f in external.items() if f.get("type") == "real"}
        self.inverse: dict[str, str] = {}
        self.widths: set[str] = set()
        for record in records:
            name, fields = str(record["name"]), record["fields"]
            text = _expression_text(fields)
            if fields.get("nature") == "external" or text is None:
                continue
            if name.startswith(CMASS_PREFIX):
                mass = name[len(CMASS_PREFIX) :]
                if mass not in real:
                    continue
                # The text before the width: the expression of an empty width
                # less its closing parenthesis.
                head = pole_mass_expression(mass, "")[:-1]
                width = text[len(head) : -1] if text.startswith(head) else None
                if (
                    width is not None
                    and width in external
                    and text == pole_mass_expression(mass, width)
                ):
                    self.inverse[name] = mass
                    self.widths.add(width)
            elif name.startswith(LINE_MASS_PREFIX):
                mass = name[len(LINE_MASS_PREFIX) :]
                if mass in real and text == mass:
                    self.inverse[name] = mass
        self.masses = {
            self.inverse.get(name, name)
            for name in (
                str(p["fields"]["mass"]["name"])
                for p in raw.collections.get("particles", ())
            )
        } & set(external)

    def former_mass_input(self, text: str | None) -> bool:
        """An internal value that is exactly an external mass or its pole
        mass (``pole_mass_expression`` of one; the former Yukawa inputs)."""

        from .model_cms import pole_mass_expression

        if text is None:
            return False
        if text in self.masses:
            return True
        return any(
            text == pole_mass_expression(mass, width)
            for mass in self.masses
            for width in self.widths
        )


def family_payload(raw: Any) -> list[Any]:
    """The fingerprint of ``raw``'s executed declarations that is the same
    for a source and every complex-mass model derived from it, at any card:
    every record of every collection with its fields as written, except

    * display-only fields (``DISPLAY_FIELDS``) and provenance records;
    * the complex-mass transform's own work, recognised by fixed structural
      rules on the declarations (``TransformShape``; no stored record of the
      transform is read, so no claim in one changes this fingerprint) and
      undone or left out: its pole-mass and line-mass parameters (left out,
      renamed back to their masses in every expression and the particles'
      mass references; no particle width reference is kept), the bound
      ``reglog`` helper's body (which it may replace), and the values,
      natures, types and SLHA addresses of the parameters it may rewrite,
      which are named only: every external parameter (numeric inputs,
      value-independent like the sheet certificate), every width (a
      particle's width reference, the width of a pole-mass alias), the
      convention parameters, every internal parameter of value exactly
      ``1.0`` (the restriction's ones and ``CMSParam``) and every internal
      parameter whose value is exactly an external mass or its pole mass
      (the former Yukawa inputs);
    * the ``type`` of internal parameters (the transform makes them complex);

    and the helper binding map with its scope (executed declarations).
    Repaired as the certificate is
    (``covariant_model.repair_source_declarations``)."""

    from .covariant_model import repair_source_declarations
    from .model_cms import CONVENTION_PARAMETERS

    try:
        repaired = repair_source_declarations(raw)
    except (ValueError, NotImplementedError):
        repaired = raw
    collections = repaired.collections
    shape = TransformShape(repaired)
    inverse = shape.inverse
    bindings = dict(raw.metadata.get("function_bindings", {}))
    widths = {
        str(record["fields"]["width"]["name"])
        for record in collections.get("particles", ())
    } | shape.widths
    widths.discard("ZERO")
    named_only = widths | set(CONVENTION_PARAMETERS)
    reglog = bindings.get("reglog")
    out: dict[str, list[Any]] = {}
    for name, records in sorted(collections.items()):
        rows = []
        for record in records:
            fields = record["fields"]
            if name == "parameters":
                if record["name"] in inverse:
                    continue  # a pole or line mass of the transform
                text = _expression_text(fields)
                if (
                    fields.get("nature") == "external"
                    or record["name"] in named_only
                    or text == "1.0"
                    or shape.former_mass_input(text)
                ):
                    rows.append([record["id"], record["name"]])
                    continue
                fields = {k: v for k, v in fields.items() if k != "type"}
            elif name in ("counterterm_parameters", "couplings"):
                fields = {k: v for k, v in fields.items() if k != "type"}
            elif name == "particles":
                # The mass reference with the pole-mass rename undone; no
                # width reference (the transform points every particle of a
                # pole mass, ghosts included, at ZERO; a width only names a
                # numeric input, value-independent as above).
                fields = {k: v for k, v in fields.items() if k != "width"}
                fields["mass"] = _rename(str(fields["mass"]["name"]), inverse)
            elif name == "functions" and record["id"] == reglog:
                fields = {k: v for k, v in fields.items() if k not in ("expr",)}
            rows.append(
                [
                    record["id"],
                    record["name"],
                    record.get("ufo_type"),
                    _plain(fields, inverse),
                ]
            )
        out[str(name)] = rows
    return [
        "five-flavour-family",
        out,
        _plain(bindings, {}),
        raw.metadata.get("function_binding_scope"),
    ]


# Recognition memo: keyed on the bytes of everything the fingerprint can read
# (the canonical JSON of the whole raw model, ``raw.to_dict()``: collections,
# metadata, capabilities, name), about a tenth of the fingerprint's cost.
_FAMILY: dict[str, bool] = {}


def raw_model_digest(raw: Any) -> str:
    """The sha256 of ``raw``'s canonical JSON (``raw.to_dict()``)."""

    return hashlib.sha256(
        json.dumps(
            raw.to_dict(), sort_keys=True, separators=(",", ":"), default=str
        ).encode()
    ).hexdigest()


def in_five_flavour_family(raw: Any) -> bool:
    """Whether ``raw`` (a source model or a complex-mass model derived from
    one) is a recorded copy of the five-flavour electroweak models by its
    executed declarations (``family_fingerprint``); memoised on the bytes of
    the whole raw model (``raw_model_digest``)."""

    if raw is None:
        return False
    key = raw_model_digest(raw)
    found = _FAMILY.get(key)
    if found is None:
        found = _FAMILY[key] = family_fingerprint(raw) in FIVE_FLAVOUR_FAMILY
    return found


REFUSAL_KEY = "cms-five-flavour-massive-b"


def bottom_mass_name(raw: Any) -> str | None:
    """The mass parameter of the PDG 5 particle of ``raw`` (a complex-mass
    model's line or pole mass read as the mass it renames, recognised by the
    structural rules of ``TransformShape``), None without one or when it is
    ``ZERO``."""

    inverse = TransformShape(raw).inverse
    for record in raw.collections.get("particles", ()):
        if int(record["fields"]["pdg_code"]) == 5:
            name = str(record["fields"]["mass"]["name"])
            name = inverse.get(name, name)
            return None if name.upper() == "ZERO" else name
    return None


def _text(value: Any) -> str:
    if isinstance(value, (tuple, list)):
        return str(value[0]) if len(value) == 1 else f"complex({value[0]},{value[1]})"
    return str(value)


class MassiveBottomGuard:
    """The ``cms-five-flavour-massive-b`` decision of one eligible request
    (``massive_b_guard``): a complex-mass model of the five-flavour family
    whose own counterterm content binds the counterterm parameters
    ``parameters`` of the affected set (``affected_parameters``).
    ``require`` refuses an evaluation whose bottom mass is not zero."""

    def __init__(self, raw: Any, name: str, parameters, corrections, where: str):
        self.model = str(raw.name).removesuffix("_cms")
        self.name = name
        self.parameters = tuple(sorted(parameters))
        self.corrections = tuple(corrections)
        self.where = where

    def value(
        self,
        values: Mapping[str, Any],
        defaults: Mapping[str, Any],
        raw: Any = None,
    ) -> str | None:
        """The bottom mass of an evaluation as text when it is not zero, else
        None: the evaluation's value (``values``: fixed, given or set),
        else the model's default (``defaults``: its adjustable inputs at the
        card), else, for a mass that is no input, its value in ``raw`` at its
        restriction card (a mass the restriction removed as zero); each
        text read by the scalar front end's lowering (``external_number``). A
        text that is no number is taken as not zero (refused, never served)."""

        from .scalar_frontend import external_number

        if self.name in values:
            text = _text(values[self.name])
        elif self.name in defaults:
            text = _text(defaults[self.name])
        else:
            record = None
            if raw is not None:
                # The card's value as the loop route's restriction reads it
                # (``prepare_loop_restrictions``: exact card values on the
                # external records), e.g. a bottom mass the restriction
                # removed as zero.
                restriction = raw.metadata.get("restriction", {})
                if restriction.get("card") is not None and not restriction.get(
                    "applied", False
                ):
                    from .model_restrictions import prepare_loop_restrictions

                    raw = prepare_loop_restrictions(raw, simplify=False).derived
                record = next(
                    (
                        r
                        for r in raw.collections.get("parameters", ())
                        if r["name"] == self.name
                    ),
                    None,
                )
            source = (record or {}).get("fields", {}).get("value") or {}
            if source.get("kind") != "expression":
                return None
            text = str(source.get("expression"))
        number = external_number(text)
        if number is not None and number == (0, 0):
            return None
        return text.strip()

    def require(
        self,
        values: Mapping[str, Any],
        defaults: Mapping[str, Any],
        raw: Any = None,
    ) -> None:
        """Refuse (``cms-five-flavour-massive-b``) when the evaluation's bottom
        mass is not zero (``value``)."""

        from .model_cms import ComplexMassSchemeUnsupported, _massive_b_reason

        mass = self.value(values, defaults, raw)
        if mass is None:
            return
        shown = ", ".join(self.parameters[:4]) + (
            f" and {len(self.parameters) - 4} more" if len(self.parameters) > 4 else ""
        )
        raise ComplexMassSchemeUnsupported(
            REFUSAL_KEY,
            f"{self.where}evaluates the electroweak counterterms ("
            + ", ".join(sorted(self.corrections))
            + f" corrections; its counterterms bind {shown}) in the "
            "complex-mass scheme with the "
            f"bottom mass {self.name} = {mass}; "
            + _massive_b_reason(self.model)
            + ". Set the bottom mass to zero, select the strong correction "
            "alone, use the real on-shell scheme, or a four- or three-flavour "
            "model (loop_qcd_qed_sm_Gmu_4FS / _3FS, loop_qcd_qed_sm_4FS) once "
            "pyAmpliCol accepts them",
        )


def massive_b_guard(
    compiled: Any,
    binding: Callable[[], ContentBinding],
    *,
    corrections: Iterable[str],
    fixed: Mapping[str, Any] | None = None,
    where: str = "",
    facts: ModelFacts | None = None,
) -> MassiveBottomGuard | None:
    """The ``cms-five-flavour-massive-b`` guard of a request on ``compiled``
    from its own counterterm content, or None when it is outside the domain,
    decided in this order so that nothing is evaluated on another model:
    the complex-mass scheme (the model's source options), the five-flavour
    family (its executed declarations, ``in_five_flavour_family``), a
    bottom mass parameter, and the counterterm parameters of the affected set
    (``affected_parameters``) that the content binds (``binding()``, a
    ``content_binding``, formed only here). A request of the strong
    correction alone binds none by the affected set's construction (its
    content is the strong counterterms), so its content is not formed.
    ``facts`` (a ``ModelFacts`` of ``compiled``'s raw model, None: formed
    here) holds what the raw model alone decides."""

    from .model_cms import scheme_metadata

    if scheme_metadata(compiled) is None:
        return None
    raw = getattr(compiled, "raw_loop_model", None)
    facts = ModelFacts(raw) if facts is None else facts
    if not facts.family:
        return None
    from .v2.ew_policy import correction_orders

    strong = correction_orders(compiled, dict(fixed or {})).strong
    corrections = tuple(corrections)
    if not set(corrections) - {strong}:
        return None
    name = bottom_mass_name(raw)
    if name is None:
        return None
    fixed = dict(fixed or {})
    defaults = getattr(compiled, "parameter_defaults", {})
    settled = name in fixed or name not in defaults
    if (
        settled
        and MassiveBottomGuard(raw, name, (), corrections, where).value(
            fixed, defaults, raw
        )
        is None
    ):
        # A bottom mass settled at zero (fixed at zero, or no input and zero
        # at the card): nothing to refuse and nothing to fix.
        return None
    bound = binding()
    found = bound.names & facts.affected(strong)
    if not found:
        return None
    return MassiveBottomGuard(raw, name, found, corrections, where)


def unsupported_helpers(raw: Any) -> dict[str, str]:
    """The helpers of ``raw`` (binding name -> declared Function name) whose
    bound record IS a function without a complex-mass continuation (its
    declared name is one of ``model_cms.CMS_UNSUPPORTED_HELPERS``, e.g.
    MG5_aMC's ``B0F``), whatever name binds it."""

    from .model_cms import CMS_UNSUPPORTED_HELPERS

    if raw is None:
        return {}
    records = raw.collections.get("functions", ())
    return {
        str(name): str(records[index]["name"])
        for name, index in dict(raw.metadata.get("function_bindings", {})).items()
        if isinstance(index, int)
        and 0 <= index < len(records)
        and str(records[index]["name"]) in CMS_UNSUPPORTED_HELPERS
    }


# ------------------------------------------- the counterterm content's binding


def _source_names(text: str) -> set[str]:
    """The identifiers a UFO value text reads (not attributes such as
    ``cmath.pi``); a text the tokenizer does not read reads nothing."""

    import io

    names: set[str] = set()
    previous = None
    try:
        for token in tokenize.generate_tokens(io.StringIO(text).readline):
            if token.type == tokenize.NAME and previous != ".":
                names.add(token.string)
            if token.type not in {tokenize.NL, tokenize.NEWLINE, tokenize.COMMENT}:
                previous = token.string
    except (tokenize.TokenError, SyntaxError, IndentationError):
        return set()
    return names


def _value_texts(value: Any) -> list[str]:
    """The texts of a record's ``value`` (an expression, or the terms of a
    Laurent value)."""

    if isinstance(value, Mapping) and value.get("kind") == "expression":
        return [str(value.get("expression"))]
    if isinstance(value, Mapping) and value.get("kind") == "laurent":
        return [str(term[1]) for term in value.get("terms", ())]
    return _strings(value)


class Declarations:
    """The name graph of a raw model's executed declarations: what each
    parameter, counterterm parameter and coupling reads (its value texts) and
    what each bound helper's body reads (its arguments left out). The
    lowering inlines the counterterm parameters into the couplings
    (``model_expressions.lower_scalar_definitions``), so what a coupling
    binds is read here, on the declarations the lowering consumes."""

    def __init__(self, raw: Any):
        self.reads: dict[str, set[str]] = {}
        for collection in ("parameters", "counterterm_parameters", "couplings"):
            for record in raw.collections.get(collection, ()):
                names: set[str] = set()
                for text in _value_texts(record["fields"].get("value")):
                    names |= _source_names(text)
                self.reads[str(record["name"])] = names
        self.counterterm_parameters = frozenset(
            str(r["name"]) for r in raw.collections.get("counterterm_parameters", ())
        )
        records = raw.collections.get("functions", ())
        # binding name -> declared Function name
        self.helpers: dict[str, str] = {}
        for name, index in dict(raw.metadata.get("function_bindings", {})).items():
            if not (isinstance(index, int) and 0 <= index < len(records)):
                continue
            fields = records[index]["fields"]
            arguments = set(_strings(fields.get("arguments")))
            self.helpers[str(name)] = str(records[index]["name"])
            self.reads[str(name)] = _source_names(str(fields.get("expr") or "")) - (
                arguments
            )

    def closure(self, seeds: Iterable[str]) -> frozenset[str]:
        """Every name ``seeds`` read, directly or through the definitions and
        helper bodies they read (the seeds included)."""

        seen: set[str] = set()
        pending = list(seeds)
        while pending:
            name = pending.pop()
            if name in seen:
                continue
            seen.add(name)
            pending.extend(self.reads.get(name, ()))
        return frozenset(seen)


class ContentBinding(NamedTuple):
    """What a process's own counterterm content binds
    (``content_binding``): every declaration name its couplings and field
    coefficients read, closed over the definitions and helper bodies."""

    names: frozenset[str]
    declarations: Declarations

    @property
    def helpers(self) -> frozenset[str]:
        return frozenset(self.names & set(self.declarations.helpers))


def content_binding(
    raw: Any,
    rules: Iterable[Any],
    fields: Iterable[Any],
    declarations: Declarations | None = None,
) -> ContentBinding:
    """The binding of a counterterm content on ``raw`` (the request model's
    raw source): ``rules`` are the counterterm rules it evaluates (each
    entry's source coupling), ``fields`` the external field insertions'
    rules (their source coefficient texts, else their lowered coefficient's
    model symbols). ``declarations``: ``raw``'s, None: formed here."""

    declarations = Declarations(raw) if declarations is None else declarations
    seeds: set[str] = set()
    for rule in rules:
        for entry in rule.entries:
            seeds.add(str(entry.coupling.name))
    for rule in fields:
        terms = getattr(rule, "source_terms", None)
        if terms is not None:
            for _power, text in terms:
                seeds |= _source_names(str(text))
        else:
            expression = getattr(rule.coefficient, "expression", None)
            if expression is not None:
                seeds |= {
                    name.removeprefix("UFO::")
                    for name in (s.get_name() for s in expression.get_all_symbols())
                }
    return ContentBinding(declarations.closure(seeds), declarations)


def _species_orders(raw: Any) -> dict[int, set[str]]:
    """|PDG| -> the orders of the ordinary vertices of one order name that
    hold the species (MadLoop's ``is_perturbating``,
    ``loops.graphs._species_orders``), from the declarations."""

    couplings = raw.collections.get("couplings", ())
    particles = raw.collections.get("particles", ())
    found: dict[int, set[str]] = {}
    for record in raw.collections.get("vertices", ()):
        fields = record["fields"]
        names: set[str] = set()
        for _key, reference in _mapping_items(fields.get("couplings")):
            index = reference.get("id") if isinstance(reference, Mapping) else None
            if index is None:
                continue
            for name, power in _mapping_items(couplings[index]["fields"].get("order")):
                if power:
                    names.add(str(name))
        if len(names) != 1:
            continue
        for reference in fields.get("particles", ()):
            pdg = abs(int(particles[reference["id"]]["fields"]["pdg_code"]))
            found.setdefault(pdg, set()).update(names)
    return found


def affected_parameters(
    raw: Any, strong: str | None, declarations: Declarations | None = None
) -> frozenset[str]:
    """The counterterm parameters of ``raw`` that its electroweak
    counterterms bind and no strong one does, decided from the declarations
    alone (the same for every request): a counterterm coupling is
    electroweak (strong) when one of its loop alternatives is a loop of an
    order other than ``strong`` (of ``strong``): each particle of it holds
    an ordinary vertex of that order alone, as the recursion admits a loop
    (``ct_recursion.admitted_alternatives``); a field counterterm is
    electroweak (strong) when its key holds an order other than ``strong``
    (``strong``). The binding is closed over the definitions
    (``Declarations``; ``raw``'s ``declarations``, None: formed here)."""

    declarations = Declarations(raw) if declarations is None else declarations
    species = _species_orders(raw)
    particles = raw.collections.get("particles", ())
    orders = [str(r["name"]) for r in raw.collections.get("coupling_orders", ())]
    electroweak: set[str] = set()
    strong_seeds: set[str] = set()

    for record in raw.collections.get("counterterm_vertices", ()):
        fields = record["fields"]
        groups = fields.get("loop_particles") or ()
        for key, reference in _mapping_items(fields.get("couplings")):
            items = key.get("items", ()) if isinstance(key, Mapping) else key
            group = items[-1] if items else 0
            alternatives = groups[group] if group < len(groups) else ()
            name = (
                str(reference.get("name")) if isinstance(reference, Mapping) else None
            )
            if name is None:
                continue
            kinds: set[str] = set()
            for alternative in alternatives:
                # Each particle perturbative in some order of the loop's
                # correction: the loop is one of every order all its
                # particles are perturbative in.
                sets = [
                    species.get(
                        abs(int(particles[r["id"]]["fields"]["pdg_code"])), set()
                    )
                    for r in alternative
                ]
                common = set.intersection(*sets) if sets else set()
                kinds |= common
            if kinds - {strong}:
                electroweak.add(name)
            if strong in kinds:
                strong_seeds.add(name)
    for record in particles:
        for key, groups in _mapping_items(record["fields"].get("counterterm")):
            powers = _key_powers(key)
            named = {
                orders[i] for i, power in enumerate(powers[: len(orders)]) if power
            }
            texts = {name for text in _strings(groups) for name in _source_names(text)}
            if named - {strong}:
                electroweak |= texts
            if strong in named:
                strong_seeds |= texts
    bound = declarations.closure(electroweak) - declarations.closure(strong_seeds)
    return frozenset(bound & declarations.counterterm_parameters)


class ModelFacts:
    """What the raw model ``raw`` alone decides of the complex-mass model
    domain, each formed on first use and kept: the family recognition, the
    declarations and the affected sets. A generation's decisions share one
    per raw model object (``preparation_cache.PreparationMemo.model_facts``)."""

    def __init__(self, raw: Any):
        self.raw = raw
        self._affected: dict[str | None, frozenset[str]] = {}

    @cached_property
    def family(self) -> bool:
        return in_five_flavour_family(self.raw)

    @cached_property
    def declarations(self) -> Declarations:
        return Declarations(self.raw)

    def affected(self, strong: str | None) -> frozenset[str]:
        if strong not in self._affected:
            self._affected[strong] = affected_parameters(
                self.raw, strong, self.declarations
            )
        return self._affected[strong]


def _mapping_items(value: Any) -> list[tuple[Any, Any]]:
    """The (key, value) items of a raw record's mapping (the loader's encoded
    ``{"kind": "mapping", "entries": [[key, value], ...]}`` or a plain one)."""

    if isinstance(value, Mapping) and value.get("kind") == "mapping":
        return [tuple(entry) for entry in value.get("entries", ())]
    if isinstance(value, Mapping):
        return list(value.items())
    return []


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping) and value.get("kind") in ("mapping", "tuple"):
        items = value.get("entries", value.get("items", ()))
        return [text for item in items for text in _strings(item)]
    if isinstance(value, Mapping):
        return [text for item in value.values() for text in _strings(item)]
    if isinstance(value, (list, tuple)):
        return [text for item in value for text in _strings(item)]
    return []


def _key_powers(key: Any) -> tuple[int, ...]:
    """A particle counterterm key's coupling-order powers (the last position
    is the loop group, ``loops.wavefunction``)."""

    if isinstance(key, str):
        try:
            import ast

            key = ast.literal_eval(key)
        except (ValueError, SyntaxError):
            return ()
    if isinstance(key, Mapping) and key.get("kind") == "tuple":
        key = key.get("items", ())
    if not isinstance(key, (list, tuple)):
        return ()
    return tuple(int(power) for power in key[:-1] if isinstance(power, int))


def require_complex_mass_helpers_used(compiled: Any, binding: ContentBinding) -> None:
    """Refuse (``cms-model-helper``) a complex-mass request whose own
    counterterm content (``binding``, a ``content_binding``) reaches a
    helper without a complex-mass continuation (``unsupported_helpers``). An
    unused one, or another function merely bound under such a name
    (``B0F = complexconjugate``), is not refused."""

    from .model_cms import (
        CMS_UNSUPPORTED_HELPERS,
        ComplexMassSchemeUnsupported,
        scheme_metadata,
    )

    if scheme_metadata(compiled) is None:
        return
    unsupported = {
        name: function
        for name, function in binding.declarations.helpers.items()
        if function in CMS_UNSUPPORTED_HELPERS
    }
    used = sorted(set(unsupported) & binding.helpers)
    if used:
        raise ComplexMassSchemeUnsupported(
            "cms-model-helper",
            "the request evaluates the helper "
            + ", ".join(
                f"{name} (the function {unsupported[name]}: "
                f"{CMS_UNSUPPORTED_HELPERS[unsupported[name]]})"
                for name in used
            )
            + " in the complex-mass scheme",
        )


__all__ = [
    "DISPLAY_FIELDS",
    "FIVE_FLAVOUR_FAMILY",
    "REFUSAL_KEY",
    "ContentBinding",
    "Declarations",
    "MassiveBottomGuard",
    "ModelFacts",
    "TransformShape",
    "affected_parameters",
    "bottom_mass_name",
    "content_binding",
    "family_fingerprint",
    "family_payload",
    "in_five_flavour_family",
    "massive_b_guard",
    "raw_model_digest",
    "require_complex_mass_helpers_used",
    "unsupported_helpers",
]
