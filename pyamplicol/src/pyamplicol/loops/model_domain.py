# SPDX-License-Identifier: 0BSD
"""The model domain of the complex-mass scheme with a massive b.

The five-flavour electroweak models loop_qcd_qed_sm and loop_qcd_qed_sm_Gmu
(their recorded copies) are not valid with a massive b in the complex-mass
scheme in their electroweak counterterms (the models' author, UFOmodeldb
issue 2; measured: u d~ > t b~ [QED] at MB = 4.5 is 17 to 56 % off Recola
2.3.0 in the finite part, linearly in the widths). ``cms-five-flavour-massive-b``
refuses exactly that, decided on every route that can evaluate from the
executed content of the model, the scheme, the admitted Born / loop pairs and
the effective bottom mass of that evaluation; no route depends on a record
written earlier (``require_massive_b_domain``):

* the model: one of the recorded copies by its executed declarations
  (``family_fingerprint``), recognised in the source model and in any
  complex-mass model derived from it (a saved reusable model, an artifact's
  model, written by this version or before), with display-only attributes
  (TeX names, line styles) ignored; anything else is outside the domain and is
  never evaluated by this guard;
* the scheme: the complex-mass record of the model's source options;
* the pairs: a Born / loop pair evaluates an electroweak counterterm when its
  loop amplitude order, less the one-loop increment of a requested correction
  other than the strong one, is the order of a tree amplitude of the process
  (``electroweak_counterterm_pairs``);
* the bottom mass: the mass parameter of the PDG 5 particle at the values the
  evaluation uses (``bottom_mass``), each value text read by the scalar front
  end's own lowering (``scalar_frontend.external_number``).
"""

from __future__ import annotations

import hashlib
import json
import tokenize
from collections.abc import Iterable, Mapping
from typing import Any

# The display-only fields of a UFO record: the lowering never reads them.
DISPLAY_FIELDS = frozenset({"texname", "antitexname", "line"})
# Provenance records of the loader and the transforms (not executed).
PROVENANCE_FIELDS = frozenset({"value_source", "expression_source"})
# The one-loop increment of a correction order (MadLoop's [virt=X]).
CORRECTION_INCREMENT = 2

# The family fingerprints (``family_fingerprint``) of the recorded copies of
# the five-flavour electroweak models, the same eight sources whose sheet
# certificates ``shipped_profiles.REAL_MASS_PRINCIPAL_CERTIFICATES`` records
# (the shipped copies, UFOmodeldb 60ee58bb and 6ca4b120, MG5_aMC's downloads).
FIVE_FLAVOUR_FAMILY: frozenset[str] = frozenset(
    {
        # loop_qcd_qed_sm: the shipped copy, UFOmodeldb 60ee58bb, UFOmodeldb
        # 6ca4b120, MG5_aMC's download.
        "6b49cbdb52e051ed1863bb8b2d21ca5534d4b56728be5eba3a7f63b3e4716356",
        "8dfed11006cc8cb8e0643f687413e870cdd252a7682a2d4c411a1b15c4fdf9e1",
        "c6d9ccc326655a9caa45d168317cf71002514685576fc59672fa0bf040c6d82d",
        "a8288fdc4ab4b636470a367f7e6ae7a93fa09122202bbd7fd558c3740ed4fd22",
        # loop_qcd_qed_sm_Gmu: the shipped copy, UFOmodeldb 60ee58bb, UFOmodeldb
        # 6ca4b120, MG5_aMC's download.
        "ccac05c5a00770e6da5e874acccb0a572aacee58b0cc5e4a85868321c760dbe4",
        "7262696e8d2bc9572c97bf1d623b8a58e89ff1f8ed386e62ffe32e80812556b8",
        "d9fbe15b0caff31df4280140c8a8982edb6461e1c0fdd706874d29b0f833b33f",
        "8e73420efddebe2f303a1cee4000f5586cd0062dcc38df2acbe00456006e7210",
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


def family_payload(raw: Any) -> list[Any]:
    """The fingerprint of ``raw``'s executed declarations that is the same
    for a source and every complex-mass model derived from it, at any card:
    every record of every collection with its fields as written, except

    * display-only fields (``DISPLAY_FIELDS``) and provenance records;
    * the complex-mass transform's own work, undone or left out: its added
      pole-mass and line-mass parameters, its renames of the masses to them
      (in every expression and the particles' mass references; no particle
      width reference is kept), the
      bound ``reglog`` helper's body (which it may replace), and the values,
      natures, types and SLHA addresses of the parameters it may rewrite: every
      external parameter (numeric inputs, value-independent like the sheet
      certificate), every particle width, the convention parameters and the
      former Yukawa inputs;
    * the ``type`` of internal parameters (the transform makes them complex);

    and the helper binding map with its scope. Repaired as the certificate is
    (``covariant_model.repair_source_declarations``)."""

    from .covariant_model import repair_source_declarations
    from .model_cms import CONVENTION_PARAMETERS, METADATA_KEY

    scheme = raw.metadata.get(METADATA_KEY) or {}
    inverse = {alias: mass for mass, alias in dict(scheme.get("masses", {})).items()}
    inverse.update(
        {alias: mass for mass, alias in dict(scheme.get("lines", {})).items()}
    )
    try:
        repaired = repair_source_declarations(raw)
    except (ValueError, NotImplementedError):
        repaired = raw
    collections = repaired.collections
    bindings = dict(raw.metadata.get("function_bindings", {}))
    widths = {
        str(record["fields"]["width"]["name"])
        for record in collections.get("particles", ())
    } | set(dict(scheme.get("widths", {})).values())
    widths.discard("ZERO")
    named_only = (
        widths
        | set(CONVENTION_PARAMETERS)
        | set(dict(scheme.get("yukawas", {})))
        | set(scheme.get("ones", ()))
    )
    reglog = bindings.get("reglog")
    out: dict[str, list[Any]] = {}
    for name, records in sorted(collections.items()):
        rows = []
        for record in records:
            fields = record["fields"]
            if name == "parameters":
                if record["name"] in inverse:
                    continue  # a parameter the transform added
                if fields.get("nature") == "external" or record["name"] in named_only:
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


_FAMILY: dict[str, bool] = {}


def in_five_flavour_family(raw: Any) -> bool:
    """Whether ``raw`` (a source model or a complex-mass model derived from
    one) is a recorded copy of the five-flavour electroweak models by its
    executed declarations (``family_fingerprint``); cached per contents."""

    if raw is None:
        return False
    key = hashlib.sha256(
        json.dumps(
            [raw.collections, raw.metadata.get("function_bindings")],
            sort_keys=True,
            default=str,
        ).encode()
    ).hexdigest()
    found = _FAMILY.get(key)
    if found is None:
        found = _FAMILY[key] = family_fingerprint(raw) in FIVE_FLAVOUR_FAMILY
    return found


Orders = tuple[tuple[str, int], ...]
REFUSAL_KEY = "cms-five-flavour-massive-b"


def _orders(value: Any) -> Orders:
    """Coupling orders as a canonical tuple without zero powers."""

    items = value.items() if isinstance(value, Mapping) else value
    return tuple(sorted((str(name), int(power)) for name, power in items if power))


def electroweak_counterterm_pairs(
    pairs: Iterable[tuple[Any, Any]],
    tree_orders: Iterable[Any],
    corrections: Iterable[str],
    strong: str | None,
) -> tuple[tuple[Orders, Orders], ...]:
    """The admitted (Born, loop) amplitude-order ``pairs`` that evaluate an
    electroweak counterterm: a counterterm of a correction ``c`` (one of
    ``corrections`` other than ``strong``) enters a loop amplitude of order
    ``l`` exactly on a tree of order ``l - 2 c``, so the pair does when that is
    the order of a tree amplitude of the process (``tree_orders``). A pair
    whose loop amplitude is reached by the strong correction alone (e.g. the
    QCD correction of u d~ > t b~'s electroweak Born, Born QED^2 and loop
    QCD^2 QED^2: no tree of order QCD^2) evaluates none."""

    trees = {_orders(order) for order in tree_orders}
    electroweak = sorted(set(corrections) - {strong})
    found = []
    for born, loop in pairs:
        powers = dict(_orders(loop))
        for name in electroweak:
            if powers.get(name, 0) < CORRECTION_INCREMENT:
                continue
            tree = dict(powers)
            tree[name] -= CORRECTION_INCREMENT
            if _orders(tree) in trees:
                found.append((_orders(born), _orders(loop)))
                break
    return tuple(found)


def bottom_mass_name(raw: Any) -> str | None:
    """The mass parameter of the PDG 5 particle of ``raw`` (a complex-mass
    model's line or pole mass read as the mass it renames), None without one
    or when it is ``ZERO``."""

    from .model_cms import METADATA_KEY

    scheme = raw.metadata.get(METADATA_KEY) or {}
    inverse = {alias: mass for mass, alias in dict(scheme.get("masses", {})).items()}
    inverse.update(
        {alias: mass for mass, alias in dict(scheme.get("lines", {})).items()}
    )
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
    """The ``cms-five-flavour-massive-b`` decision of one eligible request or
    stored process (``massive_b_guard``): a complex-mass model of the
    five-flavour family whose admitted pairs ``pairs`` evaluate electroweak
    counterterms. ``require`` refuses an evaluation whose bottom mass is not
    zero."""

    def __init__(self, raw: Any, name: str, pairs, corrections, where: str):
        self.model = str(raw.name).removesuffix("_cms")
        self.name = name
        self.pairs = tuple(pairs)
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
        pairs = ", ".join(
            f"Born {dict(born)} x loop {dict(loop)}" for born, loop in self.pairs
        )
        raise ComplexMassSchemeUnsupported(
            REFUSAL_KEY,
            f"{self.where}evaluates the electroweak counterterms ("
            + ", ".join(sorted(self.corrections))
            + f" corrections; {pairs}) in the complex-mass scheme with the "
            f"bottom mass {self.name} = {mass}; "
            + _massive_b_reason(self.model)
            + ". Set the bottom mass to zero, select the strong correction "
            "alone, use the real on-shell scheme, or a four- or three-flavour "
            "model (loop_qcd_qed_sm_Gmu_4FS / _3FS, loop_qcd_qed_sm_4FS) once "
            "pyAmpliCol accepts them",
        )


def massive_b_guard(
    compiled: Any,
    *,
    corrections: Iterable[str] | None,
    pairs,
    tree_orders,
    fixed: Mapping[str, Any] | None = None,
    where: str = "",
) -> MassiveBottomGuard | None:
    """The ``cms-five-flavour-massive-b`` guard of a request or stored process
    on ``compiled``, or None when it is outside the domain, decided in this
    order so that nothing is evaluated on another model: the complex-mass
    scheme (the model's source options), the five-flavour family (its
    executed declarations, ``in_five_flavour_family``), a requested
    correction other than the strong one (``corrections``; None: unknown,
    every order of the model counts), a bottom mass parameter, and admitted
    pairs (``pairs()``, then ``tree_orders()``: callables, formed only here)
    that evaluate electroweak counterterms
    (``electroweak_counterterm_pairs``)."""

    from .model_cms import scheme_metadata

    if scheme_metadata(compiled) is None:
        return None
    raw = getattr(compiled, "raw_loop_model", None)
    if not in_five_flavour_family(raw):
        return None
    from .v2.ew_policy import correction_orders

    strong = correction_orders(compiled, dict(fixed or {})).strong
    if corrections is None:
        corrections = [str(order.name) for order in compiled.ir.orders] or ["QED"]
    if not set(corrections) - {strong}:
        return None
    name = bottom_mass_name(raw)
    if name is None:
        return None
    admitted = tuple(pairs())
    if not admitted:
        return None
    found = electroweak_counterterm_pairs(admitted, tree_orders(), corrections, strong)
    if not found:
        return None
    return MassiveBottomGuard(raw, name, found, corrections, where)


def _symbols(expression: Any) -> set[str]:
    return {symbol.get_name() for symbol in expression.get_all_symbols()}


def reached_helpers(prepared: Any, corrections: Iterable[str]) -> set[str]:
    """The helpers (by binding name) that the expressions a request on the
    prepared request model ``prepared`` evaluates reach, by the lowering's
    own dependencies: the symbols of the lowered couplings of every
    counterterm rule the request's ``corrections`` select (the rule's
    perturbation type is one of them or none) and of every tree vertex, and
    the lowered field counterterms of those corrections (the particles'
    ``counterterm`` entries), closed over the definitions they read (``UFO::``
    parameters, counterterm parameters, couplings) and the helper bodies."""

    structure = prepared.structure
    program = structure.scalars
    library = program.library
    raw = structure.raw
    selected = set(corrections)
    by_name = {
        definition.name: definition for definition in program.definitions.values()
    }
    heads: dict[str, str] = {}
    for name, (value, diagnostic, _arguments) in library.helpers.items():
        heads[value.get_name()] = name
        heads[diagnostic.get_name()] = name
    bodies = {
        head.get_name(): body for head, (_params, body) in library._bodies.items()
    }
    pending: list[set[str]] = []
    for rule in prepared.counterterms.rules.values():
        if (
            rule.perturbation_type is not None
            and rule.perturbation_type not in selected
        ):
            continue
        for member in rule.entries:
            pending.append(
                _symbols(member.coupling.value.expression)
                | _symbols(member.coupling.diagnostic)
            )
    vertices = {
        str(coupling)
        for record in raw.collections.get("vertices", ())
        for coupling in _strings(record["fields"].get("couplings"))
    }
    pending.extend({f"UFO::{name}"} for name in vertices)
    orders = [str(r["name"]) for r in raw.collections.get("coupling_orders", ())]
    for record in raw.collections.get("particles", ()):
        for key, groups in _mapping_items(record["fields"].get("counterterm")):
            powers = _key_powers(key)
            named = {
                orders[i] for i, power in enumerate(powers[: len(orders)]) if power
            }
            if named and not (named & selected):
                continue
            for text in _strings(groups):
                try:
                    lowered = library.lower(text)
                except (SyntaxError, ValueError, NotImplementedError, KeyError):
                    continue
                pending.append(_symbols(lowered.value) | _symbols(lowered.diagnostic))
    reached: set[str] = set()
    seen: set[str] = set()
    while pending:
        for symbol in pending.pop():
            if symbol in seen:
                continue
            seen.add(symbol)
            if symbol in heads:
                reached.add(heads[symbol])
                body = bodies.get(symbol)
                if body is not None:
                    pending.append(_symbols(body))
            elif symbol.startswith("UFO::"):
                definition = by_name.get(symbol[len("UFO::") :])
                if definition is not None:
                    pending.append(
                        _symbols(definition.value.expression)
                        | _symbols(definition.diagnostic)
                    )
    return reached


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


def require_complex_mass_helpers_used(
    compiled: Any, prepared: Any, corrections: Iterable[str]
) -> None:
    """Refuse (``cms-model-helper``) a complex-mass request that evaluates a
    helper without a complex-mass continuation: a helper ``reached_helpers``
    finds whose bound record IS such a function (its declared Function name is
    one of ``model_cms.CMS_UNSUPPORTED_HELPERS``, e.g. MG5_aMC's ``B0F``),
    whatever name binds it. An unused one, or another function merely bound
    under such a name (``B0F = complexconjugate``), is not refused."""

    from .model_cms import (
        CMS_UNSUPPORTED_HELPERS,
        ComplexMassSchemeUnsupported,
        scheme_metadata,
    )

    if scheme_metadata(compiled) is None:
        return
    raw = prepared.structure.raw
    records = raw.collections.get("functions", ())
    bindings = raw.metadata.get("function_bindings", {})
    unsupported = {
        name: str(records[index]["name"])
        for name, index in bindings.items()
        if isinstance(index, int)
        and 0 <= index < len(records)
        and str(records[index]["name"]) in CMS_UNSUPPORTED_HELPERS
    }
    if not unsupported:
        return
    used = sorted(set(unsupported) & reached_helpers(prepared, corrections))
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
    "CORRECTION_INCREMENT",
    "DISPLAY_FIELDS",
    "FIVE_FLAVOUR_FAMILY",
    "REFUSAL_KEY",
    "MassiveBottomGuard",
    "bottom_mass_name",
    "electroweak_counterterm_pairs",
    "family_fingerprint",
    "family_payload",
    "in_five_flavour_family",
    "massive_b_guard",
    "reached_helpers",
    "require_complex_mass_helpers_used",
]
