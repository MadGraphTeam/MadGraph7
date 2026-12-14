# SPDX-License-Identifier: 0BSD
"""Export UMAMI lookup tables without changing numerical artifact contents.

Identical final particles permit relabelling of physical colour contributions.
Other equivalences require generation certificates or exact structural keys;
equal masses or parameter defaults are not a proof. The exception is the
explicit ``--flavor-blind`` assumption: its ungenerated group members are
exported through their representative's runtime and recorded in
``grouping.assumptions``. Flavour-union members are evaluated through their
template's runtime as assignments (``Runtime.evaluate_assignments``), which
sum only their own pairing patterns. Integration multiplicities live in the
JSON, not in the C provider.
"""

from __future__ import annotations

import functools
import gzip
import json
import logging
import math
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations_with_replacement, islice, permutations
from operator import itemgetter
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .api_bundle import ApiBundlePayload
from .writer import payload_compression

if TYPE_CHECKING:
    from ..generation.process_grouping import GroupMember

_LOGGER = logging.getLogger(__name__)

FLAVOR_BLIND_ASSUMPTION = (
    "flavor-blind matrix elements: ungenerated process-group members are "
    "evaluated through their relabelled representative (assumed, not proven)"
)


@dataclass(frozen=True)
class UmamiProcessInput:
    process_id: str
    expression: str
    color_accuracy: str
    external_pdgs: tuple[int, ...]
    physics: Mapping[str, Any]
    aliases: tuple[Mapping[str, Any], ...] = ()
    color_sectors: tuple[Mapping[str, Any], ...] = ()
    # Keys certify equality of the normalized, available-helicity-summed
    # squared contribution, in this process's external momentum order.
    structural_keys: Mapping[str, str] | None = None
    # Used when re-exporting an appended compact OTF process: its previous SDK
    # contains authoritative physical LHE tags, while physics.json stays compact.
    color_flows: Mapping[str, Sequence[Sequence[int]]] | None = None
    # Ungenerated group members evaluated through this process's runtime:
    # ME_member(p) = factor * ME_this(q) with q[r] = p[permutation[r]].
    group_members: tuple[GroupMember, ...] = ()
    # Pattern count of a flavour-union template (its pattern table), if known.
    union_pattern_count: int | None = None
    # Its (fundamental, antifundamental) slot pairs per pattern, if known.
    union_pattern_pairs: Sequence[Sequence[Sequence[int]]] | None = None


def _records(value: Any) -> list[Mapping[str, Any]]:
    return [record for record in value or () if isinstance(record, Mapping)]


def _finite(value: Any, context: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"UMAMI {context} must be finite")
    return result


def _pair(value: Any) -> tuple[float, float]:
    if isinstance(value, Sequence) and not isinstance(value, str):
        return _finite(value[0], "parameter"), _finite(value[1], "parameter")
    return _finite(value, "parameter"), 0.0


def _model_tables(model: Mapping[str, Any]) -> tuple[dict, dict, dict]:
    ir = model.get("ir", model.get("model", model))
    particles = {int(p["pdg_code"]): p for p in _records(ir.get("particles"))}
    parameters = {str(p["name"]): p for p in _records(ir.get("parameters"))}
    defaults = {
        str(k): _pair(v) for k, v in model.get("parameter_defaults", {}).items()
    }
    for name, parameter in parameters.items():
        if name not in defaults and parameter.get("value") is not None:
            defaults[name] = _pair(parameter["value"])
        if name not in defaults:
            with suppress(TypeError, ValueError):
                defaults[name] = _pair(parameter.get("resolved_expression"))
    return particles, parameters, defaults


def _mass(
    particle: Mapping, parameters: Mapping, defaults: Mapping
) -> tuple[str, float]:
    name = str(particle["mass"])
    if name in defaults:
        real, imaginary = defaults[name]
    else:
        try:
            real, imaginary = float(name), 0.0
        except ValueError as exc:
            # UFO's reserved ZERO is a literal, not an independent parameter.
            if name.upper() != "ZERO":
                raise ValueError(f"UMAMI cannot resolve default mass {name!r}") from exc
            real, imaginary = 0.0, 0.0
    if imaginary or real < 0.0 or not math.isfinite(real):
        raise ValueError(f"UMAMI external mass {name!r} must be nonnegative and real")
    declaration = parameters.get(name, {})
    semantic = (
        name
        if declaration.get("nature") == "external"
        else str(declaration.get("resolved_expression", name))
    )
    if not declaration and real == 0.0:
        semantic = "0"
    return semantic, real


def _alpha_s_name(model: Mapping, physics: Mapping, parameters: Mapping) -> str | None:
    public = {p["name"]: p for p in _records(physics.get("model_parameters"))}
    explicit = model.get("extensions", {}).get("alpha_s_parameter")
    candidates = (
        [str(explicit)]
        if explicit
        else [
            name
            for name, p in parameters.items()
            if str(p.get("lhablock", "")).upper() == "SMINPUTS"
            and list(p.get("lhacode", ())) == [3]
            and p.get("nature") == "external"
        ]
    )
    candidates = [name for name in candidates if public.get(name, {}).get("mutable")]
    return candidates[0] if len(candidates) == 1 else None


def _alpha_s_power(physics: Mapping, name: str | None) -> int | None:
    """The proven power of alpha_s in the ME, see generation.alpha_s_power."""
    proof = physics.get("extensions", {}).get("alpha_s_power")
    if name is None or not isinstance(proof, Mapping) or proof.get("parameter") != name:
        return None
    power = proof.get("power")
    return power if isinstance(power, int) and power >= 0 else None


def _slha_reference(declaration: Mapping) -> dict[str, Any]:
    """The parameter card entry of an external UFO parameter, if it has one."""
    if declaration.get("nature") != "external" or not declaration.get("lhablock"):
        return {}
    return {
        "lhablock": str(declaration["lhablock"]).upper(),
        "lhacode": [int(code) for code in declaration.get("lhacode", ())],
    }


def _flow_id(word: Sequence[int]) -> str:
    return "flow:" + (",".join(str(label) for label in word) if word else "singlet")


def _word(sector: Mapping) -> tuple[int, ...]:
    return tuple(
        sector.get("word_labels") or next(iter(sector.get("color_words", ())), ())
    )


def _closed_traces(sector: Mapping | None) -> tuple[tuple[int, ...], ...]:
    """The oriented closed gluon traces of a ``"lines-and-traces"`` sector."""

    if sector is None:
        return ()
    return tuple(
        tuple(int(label) for label in trace)
        for trace in sector.get("closed_traces", ())
    )


def _sector_flow_id(sector: Mapping) -> str:
    """The native flow ID of a colour-sector record: its open-line word, then
    ``|`` and each closed trace (``physics_metadata._sector_color_id``)."""

    word = _word(sector)
    traces = _closed_traces(sector)
    if not traces:
        return _flow_id(word)
    return (
        "flow:"
        + ",".join(str(label) for label in word)
        + "".join("|" + ",".join(str(label) for label in trace) for trace in traces)
    )


def _member_label(external, relation, labels, label: int) -> int:
    """The member's external label of representative label ``label``."""

    return int(external[relation[labels[label]]]["label"])


def _relabelled_flow_id(
    word: Sequence[int], traces: Sequence[Sequence[int]], relabel
) -> str:
    """The flow ID after a leg relabelling; each closed trace starts at its
    smallest label, the traces in the order of their first labels."""

    mapped = [int(relabel(label)) for label in word]
    rotated = []
    for trace in traces:
        labels = [int(relabel(label)) for label in trace]
        start = labels.index(min(labels))
        rotated.append(labels[start:] + labels[:start])
    rotated.sort()
    return (
        "flow:"
        + ",".join(str(label) for label in mapped)
        + "".join("|" + ",".join(str(label) for label in trace) for trace in rotated)
    )


def _permutation(values: Sequence[int], count: int) -> tuple[int, ...]:
    result = tuple(int(i) for i in values)
    if sorted(result) != list(range(count)):
        raise ValueError("UMAMI external permutation is not a complete bijection")
    return result


def _side_signs(permutation: Sequence[int], incoming: int) -> tuple[int, ...]:
    """-1 where runtime slot ``r`` and input leg ``permutation[r]`` lie on
    different sides of the ``>`` (both processes have ``incoming`` initial legs)."""
    return tuple(
        -1 if (slot < incoming) != (leg < incoming) else 1
        for slot, leg in enumerate(permutation)
    )


def _signed(values: Sequence[int], signs: Sequence[int] | None) -> list[int]:
    if signs is None:
        return list(values)
    return [s * v for s, v in zip(signs, values, strict=True)]


def _member_permutation(
    member: GroupMember, count: int, incoming: int, resonant: bool = False
) -> tuple[tuple[int, ...], tuple[int, ...] | None, tuple[int, ...] | None]:
    """The ``representative leg -> member leg`` map, with the momentum and
    helicity signs (sigma, rho) of a crossed flavour-union member, else None.
    Incoming swaps are allowed; side changes only for a crossed member."""
    permutation = _permutation(member.permutation, count)
    sigma = member.crossing_momentum_signs
    if len(member.pdgs) != count or (
        sigma is None
        and any(
            (leg < incoming) != (target < incoming)
            for leg, target in enumerate(permutation)
        )
    ):
        raise ValueError(
            f"UMAMI group member {member.process_id!r} must keep initial legs initial"
        )
    if sigma is None:
        return permutation, None, None
    name = f"UMAMI crossed flavour-union member {member.process_id!r}"
    if member.patterns is None or member.conjugated:
        raise ValueError(f"{name} must be an unconjugated union member")
    if member.initial_count != incoming or tuple(sigma) != _side_signs(
        permutation, incoming
    ):
        raise ValueError(f"{name} has momentum signs that disagree with its legs")
    if resonant:
        # stage 1: the resonance legs are not relabelled across the sides
        raise ValueError(f"{name} has a template with s-channel resonances")
    return permutation, tuple(sigma), tuple(member.crossing_helicity_signs)


def _color_flow(
    word: Sequence[int],
    external: Sequence[Mapping],
    particles: Mapping,
    sector: Mapping | None = None,
) -> list[list[int]]:
    """Assign LHE tags from all-outgoing fundamental chains/adjoint cycles."""
    labels = {int(p["label"]): i for i, p in enumerate(external)}
    roles = {}
    for label, slot in labels.items():
        p = external[slot]
        representation = int(particles[int(p["pdg"])]["color"])
        if p["role"] == "initial" and abs(representation) == 3:
            representation = -representation
        roles[label] = representation
    traces = _closed_traces(sector)
    colored = [int(label) for label in word if roles[int(label)] != 1] + [
        label for trace in traces for label in trace
    ]
    if set(colored) != {label for label, rep in roles.items() if rep != 1}:
        raise ValueError("UMAMI LC word must contain every coloured external leg once")
    if len(colored) != len(set(colored)):
        raise ValueError("UMAMI LC word repeats an external leg")
    if any(rep not in (1, 3, -3, 8) for rep in roles.values()):
        raise ValueError(
            "UMAMI LHE tags require singlet, fundamental or adjoint colour"
        )
    result = [[0, 0] for _ in external]
    edge = 501
    if sector is not None and sector.get("kind") in ("open-lines", "lines-and-traces"):
        lines = _records(sector.get("open_color_lines"))
        chains = [
            [
                int(line["fundamental_label"]),
                *(int(label) for label in line.get("adjoint_labels", ())),
                int(line["antifundamental_label"]),
            ]
            for line in lines
        ]
        flattened = [label for chain in chains for label in chain] + [
            label for trace in traces for label in trace
        ]
        if sorted(flattened) != sorted(colored):
            raise ValueError("UMAMI colour-sector lines do not cover the LC word")
        for chain in chains:
            if (
                roles[chain[0]] != 3
                or roles[chain[-1]] != -3
                or any(roles[label] != 8 for label in chain[1:-1])
            ):
                raise ValueError(
                    "UMAMI colour-sector endpoints disagree with the model"
                )
            result[labels[chain[0]]][0] = edge
            for label in chain[1:-1]:
                result[labels[label]] = [edge + 1, edge]
                edge += 1
            result[labels[chain[-1]]][1] = edge
            edge += 1
        # Each oriented closed trace is its own cycle of disjoint tags, the
        # last gluon wrapping onto the first (a gluon's anticolour is the
        # colour of the gluon before it, as along an open chain).
        for trace in traces:
            if any(roles[label] != 8 for label in trace):
                raise ValueError("UMAMI closed colour traces must hold gluons only")
            for index, label in enumerate(trace):
                result[labels[label]] = [
                    edge + index,
                    edge + (index - 1) % len(trace),
                ]
            edge += len(trace)
    elif colored and all(roles[label] == 8 for label in colored):
        for index, label in enumerate(colored):
            result[labels[label]] = [edge + index, edge + (index - 1) % len(colored)]
    else:
        current = None
        for label in colored:
            role = roles[label]
            if role == 3:
                if current is not None:
                    raise ValueError(
                        "UMAMI LC word has an unterminated fundamental chain"
                    )
                current = edge
                result[labels[label]][0] = current
            elif role == 8 and current is not None:
                result[labels[label]] = [current + 1, current]
                current += 1
            elif role == -3 and current is not None:
                result[labels[label]][1] = current
                edge = current + 1
                current = None
            else:
                raise ValueError(
                    "UMAMI LC word does not describe complete fundamental chains"
                )
        if current is not None:
            raise ValueError("UMAMI LC word has an unterminated fundamental chain")
    for index, p in enumerate(external):
        if p["role"] == "initial":
            result[index].reverse()
    return result


def _picker(indices):
    """The tuple of the values at ``indices`` of a sequence (an itemgetter)."""
    if len(indices) == 1:
        index = indices[0]
        return lambda values: (values[index],)
    return itemgetter(*indices)


def _product_columns(vectors):
    """The sorted value set of each slot if the distinct helicity ``vectors``
    are their Cartesian product, else None: a slot map then acts on the set
    through its columns alone."""
    vectors = [tuple(v) for v in vectors]
    if not vectors or len(set(map(len, vectors))) != 1:
        return None
    if len(set(vectors)) != len(vectors):
        return None
    columns = [tuple(sorted(set(column))) for column in zip(*vectors, strict=True)]
    return columns if math.prod(map(len, columns)) == len(vectors) else None


class _HelicityDomains:
    """The helicity domains of a source by candidate order (see _identical_orbit),
    each sorted once: for a product set by the columns it picks."""

    def __init__(self, helicities, interned=None):
        self.values = [h["values"] for h in helicities]
        self.columns = _product_columns(self.values)
        self.interned = interned
        self.cache: dict[tuple, tuple] = {}

    def __call__(self, candidate):
        columns = self.columns
        key = (
            tuple(candidate)
            if columns is None
            else tuple([columns[slot] for slot in candidate])
        )
        domain = self.cache.get(key)
        if domain is None:
            domain = tuple(sorted(map(_picker(candidate), self.values)))
            # one object per distinct domain (orbit keys are held to the end)
            if self.interned is not None:
                domain = self.interned.setdefault(domain, domain)
            self.cache[key] = domain
        return domain


def _replay_keeps_signs(
    permutation: Sequence[int],
    pattern_pairs: Sequence[Sequence[Sequence[int]]],
    patterns: Sequence[int],
    signs: Sequence[int],
) -> bool:
    """Whether slot map ``permutation`` takes each selected pattern's endpoint
    pairs ``(f, a) -> (permutation[f], permutation[a])`` to a selected pattern
    of the same sign."""

    index = {
        frozenset((int(f), int(a)) for f, a in pairs): pattern
        for pattern, pairs in enumerate(pattern_pairs)
    }
    selected = dict(zip(patterns, signs, strict=True))
    for pattern, sign in selected.items():
        image = index.get(
            frozenset(
                (permutation[int(f)], permutation[int(a)])
                for f, a in pattern_pairs[pattern]
            )
        )
        if image is None or selected.get(image) != sign:
            return False
    return True


def _safe_replay(process: UmamiProcessInput) -> dict[str, tuple[str, tuple[int, ...]]]:
    """Convert certified label maps; weights may fold reflection, not one flow."""
    physics = process.physics
    external = _records(physics["external_particles"])
    count = len(external)
    labels = {int(p["label"]): i for i, p in enumerate(external)}
    identity = tuple(range(count))
    colors = {str(c["id"]): c for c in _records(physics.get("color_components"))}
    result = {key: (key, identity) for key in colors}
    certificate = physics.get("extensions", {}).get("lc_topology_replay")
    if not certificate:
        # These public nontrivial mappings are certified trace reflections.
        for key, color in colors.items():
            representative = str(color.get("representative_id", key))
            if representative in colors and float(color.get("coefficient", 1.0)) == 1.0:
                result[key] = (representative, identity)
        return result
    sectors = {int(s["id"]): s for s in process.color_sectors}
    sector_flow_ids = {_flow_id(_word(s)) for s in sectors.values()}
    helicities = {tuple(h["values"]) for h in _records(physics.get("helicities"))}
    columns = _product_columns(helicities)
    for partition in _records(certificate.get("partitions")):
        if (partition.get("proof") or {}).get("status") != "proven":
            continue
        representative = sectors.get(int(partition["representative_sector_id"]))
        if representative is None:
            continue
        rep_id = _flow_id(_word(representative))
        for sector_id, pairs in zip(
            partition["active_sector_ids"], partition["label_permutations"], strict=True
        ):
            sector = sectors.get(int(sector_id))
            if sector is None:
                continue
            mapping = dict(pairs)
            try:
                perm = _permutation(
                    [labels[int(mapping[int(p["label"])])] for p in external], count
                )
            except (KeyError, ValueError):
                continue
            # No beam/PDF symmetry is assumed. Restricted helicity coverage
            # must also be invariant under the proposed external relabelling.
            if any(
                perm[i] != i for i, p in enumerate(external) if p["role"] == "initial"
            ):
                continue
            if (
                any(columns[p] != columns[i] for i, p in enumerate(perm))
                if columns is not None
                else set(map(_picker(perm), helicities)) != helicities
            ):
                continue
            word = _word(sector)
            target_ids = [_flow_id(word)]
            if sector.get("kind") == "single-trace" and len(word) > 2:
                reflected = _flow_id((word[0], *reversed(word[1:])))
                # Only an additional public flow absent from the sector plan
                # is a folded reflection. An explicit reversed sector has its
                # own proof/permutation and must not be overwritten here.
                if reflected not in sector_flow_ids:
                    target_ids.append(reflected)
            for target in target_ids:
                if target in colors and rep_id in colors:
                    result[target] = (rep_id, perm)
    return result


def _channel_pattern(order, incoming, masses, classes=None):
    """The cyclic colour order from the first incoming leg, with the final-state
    legs known only by their mass and class: orders with equal patterns share
    one phase-space map up to relabelling final-state legs of equal mass and
    class. The classes are those of _leg_classes."""
    start = order.index(0)
    rotated = order[start:] + order[:start]
    pattern = tuple(
        ("initial", slot)
        if slot < incoming
        else ("final", masses[slot], None if classes is None else classes[slot])
        for slot in rotated
    )
    return pattern, rotated


def _leg_classes(pdgs, roles):
    """The legs that flavour-blind cuts treat alike: coloured partons of any
    flavour, and colour singlets of the same PDG only."""
    return ["coloured" if role != 1 else int(pdg) for pdg, role in zip(pdgs, roles)]


def _relabelled(values, relabel):
    result = [None] * len(values)
    for slot, value in enumerate(values):
        result[relabel[slot]] = value
    return result


def _relabelled_runtime(runtime, relabel):
    return {
        **runtime,
        "permutation": [relabel[slot] for slot in runtime["permutation"]],
    }


# Phase-space partners of one colour order beyond this many are dropped: any
# subset gives correct channel weights, as each selector lists its own.
_MAX_PARTNERS = 64
# Resonance configurations of one process beyond this many are not enumerated.
_MAX_CONFIGURATIONS = 1024


def _roles(pdgs, incoming, particles):
    """The colour representation of each leg in the all-outgoing convention."""
    roles = []
    for slot, pdg in enumerate(pdgs):
        representation = int(particles[int(pdg)]["color"])
        if slot < incoming and abs(representation) == 3:
            representation = -representation
        roles.append(representation)
    return roles


def _line_blocks(word_slots, roles):
    """The complete open colour lines of an LC word in its order, or None for a
    trace or a word without fundamental lines."""
    blocks, current = [], None
    for slot in word_slots:
        if roles[slot] == 3:
            current = [slot]
        elif current is not None:
            current.append(slot)
            if roles[slot] == -3:
                blocks.append(current)
                current = None
    if not blocks or current is not None or sum(map(len, blocks)) != len(word_slots):
        return None
    return blocks


def _classify_resonances(resonances, roles):
    """Split the candidates ``(pdg, legs, color)`` of a process into the colour
    singlets a phase-space channel can follow, ``(pdg, legs)``, the coloured
    ones and the singlets decaying to coloured and colourless particles."""
    mappable, coloured, mixed = [], [], []
    for pdg, legs, color in resonances:
        if color != 1:
            coloured.append((pdg, legs, color))
        elif len({roles[slot] == 1 for slot in legs}) > 1:
            mixed.append((pdg, legs))
        else:
            mappable.append((pdg, legs))
    return mappable, coloured, mixed


# A decay of the phase-space mapping has at most this many daughters.
_MAX_DECAY_DAUGHTERS = 3


def _decays_fit(chosen):
    """Whether every resonance of the set decays to at most three daughters,
    its nested resonances and its legs that no nested resonance contains."""
    for resonance in chosen:
        children = [
            other
            for other in chosen
            if other[1] < resonance[1]
            and not any(other[1] < r[1] < resonance[1] for r in chosen)
        ]
        covered = set().union(*(other[1] for other in children))
        if len(children) + len(resonance[1] - covered) > _MAX_DECAY_DAUGHTERS:
            return False
    return True


def _configurations(resonances, limit=_MAX_CONFIGURATIONS):
    """Every set of resonances that can be mapped together, pairwise nested or
    disjoint, each decaying to at most three daughters: the non-resonant one
    first, then the larger ones first. Returns
    ``(configurations, complete)``, enumerating at most ``limit`` of them."""

    def compatible(a, b):
        return a < b or b < a or not a & b

    found, truncated = [], False

    def extend(chosen, start):
        nonlocal truncated
        # a set the mapping cannot follow may still grow into one it can
        if _decays_fit(chosen):
            found.append(tuple(chosen))
        for index in range(start, len(resonances)):
            candidate = resonances[index]
            if all(compatible(candidate[1], r[1]) for r in chosen):
                if len(found) >= limit:
                    truncated = True
                    return
                extend([*chosen, candidate], index + 1)

    extend([], 0)
    found[1:] = sorted(found[1:], key=len, reverse=True)
    return found, not truncated


def _resonance_legs(resonance, configuration):
    """The legs of a resonance with its nested resonances kept contiguous."""
    inner = [
        other
        for other in configuration
        if other[1] < resonance[1]
        and not any(other[1] < r[1] < resonance[1] for r in configuration)
    ]
    covered = set().union(*(other[1] for other in inner))
    blocks = [_resonance_legs(other, configuration) for other in inner]
    blocks += [[slot] for slot in resonance[1] - covered]
    return [slot for block in sorted(blocks, key=min) for slot in block]


def _placements(word_slots, blocks, units):
    """Phase-space orders of one colour order, generated lazily: as in AmpliCol,
    the colour singlet units follow the antiquark ends of the lines, in every
    order and every distribution over the lines, and with three or more lines
    every non-cyclic order of the lines is a partner too (the same colour
    tensor)."""
    if blocks is None:
        yield list(word_slots) + [slot for unit in units for slot in unit]
        return
    for rest in permutations(blocks[1:]):
        lines = [blocks[0], *rest]
        for unit_order in permutations(units):
            for cuts in combinations_with_replacement(
                range(len(units) + 1), len(lines) - 1
            ):
                bounds = (0, *cuts, len(units))
                order = []
                for index, line in enumerate(lines):
                    order += line
                    for unit in unit_order[bounds[index] : bounds[index + 1]]:
                        order += unit
                yield order


def _phasespace_partners(
    word_slots, singlet_slots, roles, configurations, required=frozenset()
):
    """The phase-space orders and resonance configurations integrating one
    colour order together, the first one its own: ``[(order, configuration)]``
    with ``configuration`` one of the process's ``configurations`` of
    ``(pdg, legs)``. A resonance decaying to coloured particles applies only if
    they are a complete colour line of this order. At most ``_MAX_PARTNERS``
    configurations are kept, in their order, and as many placements of each
    as fit. A configuration without a ``required`` resonance (one every diagram
    has, as the W of e+ ve) is left out when it applies with it too: its
    channel would share the peak without sampling it."""
    blocks = _line_blocks(word_slots, roles) if word_slots else None
    lines = {frozenset(block) for block in blocks or ()}
    applicable = [
        configuration
        for configuration in configurations
        if all(
            legs in lines or all(roles[slot] == 1 for slot in legs)
            for _, legs in configuration
        )
    ]
    present = {frozenset(c) for c in applicable}
    applicable = [
        c
        for c in applicable
        if not any(
            r not in c and frozenset((*c, r)) in present for r in required
        )
    ][:_MAX_PARTNERS]
    per_configuration = max(1, _MAX_PARTNERS // len(applicable))
    partners = []
    for configuration in applicable:
        top = [
            r
            for r in configuration
            if not any(r[1] < other[1] for other in configuration)
        ]
        units = [
            _resonance_legs(r, configuration)
            for r in top
            if all(roles[slot] == 1 for slot in r[1])
        ]
        covered = {slot for unit in units for slot in unit}
        units += [[slot] for slot in singlet_slots if slot not in covered]
        units.sort(key=min)
        orders = islice(_placements(word_slots, blocks, units), per_configuration)
        partners += [(order, configuration) for order in orders]
    return partners


class _InternTable(list):
    """A list with a hash index of its entries, so interning is O(1)."""

    def __init__(self):
        super().__init__()
        self.positions: dict[Any, int] = {}


def _frozen(value: Any) -> Any:
    if isinstance(value, list | tuple):
        # no call per scalar: the tables hold millions of them at 6j
        return tuple([_frozen(v) if isinstance(v, list | tuple) else v for v in value])
    return value


def _intern(table: _InternTable, value: Any) -> int:
    key = _frozen(value)
    index = table.positions.get(key)
    if index is None:
        index = table.positions[key] = len(table)
        table.append(value)
    return index


def _intern_rows(table: _InternTable, rows: list) -> int:
    """_intern of a list of flat rows of scalars (its key, as _frozen gives it)."""
    key = tuple(map(tuple, rows))
    index = table.positions.get(key)
    if index is None:
        index = table.positions[key] = len(table)
        table.append(rows)
    return index


def _intern_vector(table: _InternTable, values: list) -> int:
    """_intern of a flat list (its key is the tuple, as _frozen gives it)."""
    key = tuple(values)
    index = table.positions.get(key)
    if index is None:
        index = table.positions[key] = len(table)
        table.append(values)
    return index


def _mapping_columns(mappings):
    """The (representative id, coefficient, structural zero) columns of ``mappings``."""
    return (
        [m["representative_id"] for m in mappings],
        [m["coefficient"] for m in mappings],
        [m["structural_zero"] for m in mappings],
    )


def _intern_mappings(data, mappings, helicities, columns=None) -> int:
    """The index in ``data["helicity_mappings"]`` of ``mappings`` with their
    helicities replaced by ``helicities`` (built only when new): one column per
    field, representative ids by index into ``data["helicity_ids"]`` (schema 6).
    ``columns``: their _mapping_columns, if known."""
    table = data["helicity_mappings"]
    if len(helicities) != len(mappings):
        raise ValueError("UMAMI helicity mappings and helicities differ in length")
    key = tuple(zip(helicities, *(columns or _mapping_columns(mappings)), strict=True))
    index = table.positions.get(key)
    if index is None:
        index = table.positions[key] = len(table)
        table.append({
            "helicity": list(helicities),
            "representative": [
                _intern(data["helicity_ids"], m["representative_id"]) for m in mappings
            ],
            "coefficient": [m["coefficient"] for m in mappings],
            "structural_zero": [m["structural_zero"] for m in mappings],
        })
    return index


def _identical_orbit(
    order, flow, pdgs, incoming, helicities, word_size, domains=None, domain_of=None
):
    """An oriented physical colour tensor modulo identical outgoing labels.

    Equal keys induce the explicit bijection between the two complete orders.
    It fixes incoming slots, preserves particle identity, directed colour edges
    and the available helicity domain. Exchanging identical fermions changes
    the overall amplitude sign, not this squared physical contribution. This
    argument is independent of runtime topology/reflection reuse certificates.
    """

    def structure(candidate):
        tags = {}
        directed_edges = []
        for slot in candidate:
            for tag in flow[slot] if flow is not None else ():
                directed_edges.append(tags.setdefault(tag, len(tags) + 1) if tag else 0)
        return (
            tuple(
                ("incoming", slot) if slot < incoming else ("final", pdgs[slot])
                for slot in candidate
            ),
            tuple(directed_edges),
        )

    # ``domain_of``: the source's _HelicityDomains, shared by its colours
    helicity_domain = domain_of or _HelicityDomains(helicities, domains)
    starts = [0]
    if flow is not None and word_size:
        # Undo incoming crossing to identify oriented open-line starts from
        # the actual colour tensor. A closed trace has no such endpoints.
        pairs = [
            tuple(reversed(flow[s])) if s < incoming else tuple(flow[s])
            for s in order[:word_size]
        ]
        if all(any(pair) for pair in pairs):
            starts = [i for i, (left, right) in enumerate(pairs) if left and not right]
            if not starts:
                starts = list(range(word_size)) if all(all(p) for p in pairs) else [0]
    # Re-anchoring a trace, or cyclically rotating complete open-line blocks,
    # changes no colour tensor. Never reverse it or arbitrarily sort blocks.
    candidates = [order[i:word_size] + order[:i] + order[word_size:] for i in starts]
    # The key is (legs, colour edges, helicity domain), compared in that order.
    # The helicity domain dominates its cost and can only decide between
    # candidates tied on the cheaper structure, so build it for those alone.
    scored = [(structure(candidate), candidate) for candidate in candidates]
    best = min(score for score, _ in scored)
    return min(
        ((*score, helicity_domain(candidate)), candidate)
        for score, candidate in scored
        if score == best
    )


def _add_terms(entry, terms):
    for term in terms:
        existing = next(
            (
                value
                for value in entry["matrix_elements"]
                if value["pdg_ids"] == term["pdg_ids"]
            ),
            None,
        )
        if existing is None:
            entry["matrix_elements"].append(dict(term))
        else:
            existing["factor"] += term["factor"]


def _exported_helicities(data, relabel, helicity_groups, mappings, cache):
    """The indices of the relabelled helicity groups and mappings of a source,
    once per relabelling in ``cache``."""
    if None not in cache:
        # the distinct helicities of the source, and the groups and mappings by them
        positions: dict[tuple, int] = {}
        for group in helicity_groups.values():
            for values in group:
                positions.setdefault(tuple(values), len(positions))
        for mapping in mappings:
            positions.setdefault(tuple(mapping["helicity"]), len(positions))
        cache[None] = (
            list(positions),
            [[positions[tuple(v)] for v in g] for g in helicity_groups.values()],
            [positions[tuple(m["helicity"])] for m in mappings],
            _mapping_columns(mappings),
        )
    key = tuple(relabel)
    if key not in cache:
        vectors, group_positions, mapping_positions, columns = cache[None]
        table = data["helicities"]
        inverse = [0] * len(relabel)
        for slot, target in enumerate(relabel):
            inverse[target] = slot
        # interned in the order of the groups, then of the mappings
        indices = []
        for vector in map(_picker(inverse), vectors):
            index = table.positions.get(vector)
            if index is None:
                index = table.positions[vector] = len(table)
                table.append(list(vector))
            indices.append(index)
        groups = [[indices[k] for k in group] for group in group_positions]
        cache[key] = (
            _intern_rows(data["helicity_groups"], groups),
            _intern_mappings(
                data, mappings, [indices[k] for k in mapping_positions], columns
            ),
        )
    return cache[key]


def _exported_entry(
    data, relabel, member, contribution, helicity_groups, mappings, cache
):
    """An exported contribution with its final-state legs relabelled; its
    ``multichannels`` are filled in by _group_phasespace_channels. ``cache``
    holds the helicities of the source per relabelling."""
    pdgs, order, flow, runtime = contribution
    helicities, mappings_index = _exported_helicities(
        data, relabel, helicity_groups, mappings, cache
    )
    color_index = (
        None
        if flow is None
        else _intern_rows(data["color_flows"], _relabelled(flow, relabel))
    )
    entry_runtime = _relabelled_runtime(runtime, relabel)
    if color_index is not None:
        entry_runtime["color_index"] = color_index
    return {
        "matrix_elements": [
            {
                "pdg_ids": _intern_vector(
                    data["pdg_ids"], _relabelled(list(pdgs), relabel)
                ),
                "factor": 1.0,
            }
        ],
        "color_order": _intern_vector(
            data["color_orders"], [relabel[slot] for slot in order]
        ),
        "color_flows": color_index,
        "helicities": helicities,
        "helicity_mappings": mappings_index,
        "runtime": entry_runtime,
        "members": [] if member is None else [member],
        "multichannels": [],
    }


def _unique_partners(partners, incoming, masses):
    """The partners ``(order, configuration)`` without repeated phase-space maps:
    equal cyclic orders following the same resonances."""
    unique, seen = [], set()
    for order, configuration in partners:
        _, rotated = _channel_pattern(order, incoming, masses)
        key = (tuple(rotated), frozenset((abs(pdg), legs) for pdg, legs in configuration))
        if key not in seen:
            seen.add(key)
            unique.append((order, configuration))
    return unique


def _phasespace_key(order, configuration, relabel, incoming, masses, channels):
    """The phase-space channel of a partner in relabelled legs, recorded in
    ``channels`` under its (cyclic order, resonances) key."""
    _, rotated = _channel_pattern([relabel[slot] for slot in order], incoming, masses)
    resonances = sorted(
        (sorted(relabel[slot] for slot in legs), pdg) for pdg, legs in configuration
    )
    key = (
        tuple(rotated),
        tuple((tuple(legs), abs(pdg)) for legs, pdg in resonances),
    )
    channels.setdefault(
        key,
        {
            "phasespace_order": rotated,
            "resonances": [{"pdg": pdg, "legs": legs} for legs, pdg in resonances],
        },
    )
    return key


def _group_phasespace_channels(data, selectors, phasespace_channels):
    """One UMAMI channel per canonical phase-space channel, which samples it: the
    copies of contributions it integrates. Each copy lists its own channel first
    in ``multichannels`` (index 0 of ``phasespace_channels``), then those of its
    partners, which only enter its weight g_0 / sum_k g_k: every partner has a
    copy of its own in its channel, so the copies add up to the contribution.
    The coloured resonances of its contributions are listed for the launch."""
    groups: dict[tuple, dict] = {}
    for entry, channel_key, keys, colored in selectors:
        group = groups.setdefault(
            channel_key, {"lookup": {}, "processes": [], "colored": []}
        )
        entry["multichannels"] = [
            group["lookup"].setdefault(key, len(group["lookup"])) for key in keys
        ]
        group["processes"].append(entry)
        group["colored"] += [r for r in colored if r not in group["colored"]]
    data["channels"] = []
    for group in groups.values():
        channels = [phasespace_channels[key] for key in group["lookup"]]
        data["channels"].append(
            {
                "phasespace_order": channels[0]["phasespace_order"],
                "phasespace_channels": channels,
                "colored_resonances": group["colored"],
                "processes": group["processes"],
            }
        )


def _merge_flavour_orbits(data):
    """Merge different flavours with a common proven computation.

    Do not use runtime reflection reuse to further collapse same-flavour colour
    orders: their integration partition was already constructed physically.
    A merged flavour is evaluated by the kept selector, so the complete runtime
    evaluation (permutation, factor and colour tags included) must agree.
    """
    incoming = data["provider"]["incoming_count"]
    for channel in data["channels"]:
        candidates = {}
        kept = []
        for entry in channel["processes"]:
            runtime = entry["runtime"]
            pdgs = {term["pdg_ids"] for term in entry["matrix_elements"]}
            key = (
                runtime["process_index"],
                runtime["color_id"],
                runtime["color_index"],
                tuple(runtime["permutation"]),
                runtime["factor"],
                runtime.get("_assignment_class"),
                tuple(runtime.get("momentum_signs", ())),
                tuple(data["pdg_ids"][next(iter(pdgs))][:incoming]),
                tuple(entry["multichannels"]),
            )
            previous = next(
                (
                    other
                    for other in candidates.get(key, ())
                    if pdgs.isdisjoint(t["pdg_ids"] for t in other["matrix_elements"])
                ),
                None,
            )
            if previous is None:
                candidates.setdefault(key, []).append(entry)
                kept.append(entry)
            else:
                _add_terms(previous, entry["matrix_elements"])
                previous["members"].extend(entry["members"])
        channel["processes"] = kept
    data["channels"] = [c for c in data["channels"] if c["processes"]]


def _canonical_order(data):
    """Order entries, their terms and members by physical content, so that the
    exported order does not depend on how sources were grouped or unions formed."""
    pdgs = data["pdg_ids"]

    def flow(index):
        return () if index is None else _frozen(data["color_flows"][index])

    for channel in data["channels"]:
        for entry in channel["processes"]:
            entry["matrix_elements"].sort(key=lambda t: tuple(pdgs[t["pdg_ids"]]))
            entry["members"].sort(
                key=lambda m: (tuple(m["pdgs"]), flow(m["color_flows"]))
            )
        channel["processes"].sort(
            key=lambda e: (
                tuple(pdgs[e["matrix_elements"][0]["pdg_ids"]]),
                flow(e["color_flows"]),
            )
        )


def _export_helicities(data, runtime_helicities):
    """Map runtime helicities to exported ones, given in the input leg order
    (a crossed member's flipped by its helicity signs rho): each runtime's
    ``helicity_export`` is an index into ``data["helicity_exports"]``."""
    entries = [e for c in data["channels"] for e in c["processes"]]
    # the export of a (runtime process, permutation, signs), shared by its runtimes
    cache: dict[tuple, int] = {}
    for runtime in [e["runtime"] for e in entries] + [
        m["runtime"] for e in entries for m in e["members"]
    ]:
        permutation = runtime["permutation"]
        signs = runtime.get("_helicity_signs")
        key = (
            runtime["process_index"],
            tuple(permutation),
            tuple(runtime.get("momentum_signs", ())),
            signs,
        )
        if key not in cache:
            exported = []
            for values in runtime_helicities[runtime["process_index"]]:
                ordered = [0] * len(values)
                for runtime_leg, input_leg in enumerate(permutation):
                    ordered[input_leg] = values[runtime_leg]
                if signs is not None:
                    for runtime_leg, input_leg in enumerate(permutation):
                        ordered[input_leg] *= signs[runtime_leg]
                exported.append(_intern_vector(data["helicities"], ordered))
            cache[key] = _intern_vector(data["helicity_exports"], exported)
        runtime["helicity_export"] = cache[key]


def build_umami_metadata(
    *,
    processes: Sequence[UmamiProcessInput],
    compiled_model: Mapping[str, Any],
    artifact_id: str | None = None,
) -> tuple[dict[str, Any], ...]:
    """Return separate, directly consumable metadata documents per provider.

    Each provider exports sources ``(process, member)``: a generated process
    (``member`` is None) or one of its ungenerated group members, evaluated
    through the process's runtime without a runtime row of its own.
    """
    particles, parameters, defaults = _model_tables(compiled_model)
    groups: list[tuple[tuple, list[tuple], list[tuple[str, float]]]] = []

    def physical(source, incoming: int) -> tuple:
        process, member = source
        pdgs = process.external_pdgs if member is None else tuple(member.pdgs)
        return pdgs[:incoming], tuple(sorted(pdgs[incoming:]))

    def place(signature, source, masses, preferred=None):
        # Alternative selections of the same external process are not additive.
        key = physical(source, signature[1])
        compatible = next(
            (
                g
                for g in ([preferred] if preferred else []) + groups
                if g[0] == signature
                and all(physical(other, signature[1]) != key for other in g[1])
            ),
            None,
        )
        if compatible is None:
            compatible = (signature, [], masses)
            groups.append(compatible)
        compatible[1].append(source)
        return compatible

    for process in processes:
        external = _records(process.physics.get("external_particles"))
        if not external or len(external) != len(process.external_pdgs):
            raise ValueError(
                f"UMAMI process {process.process_id!r} lacks resolved external metadata"
            )
        if tuple(int(p["pdg"]) for p in external) != process.external_pdgs:
            raise ValueError("UMAMI external PDGs disagree with resolved physics")
        incoming = sum(p["role"] == "initial" for p in external)
        if [p["role"] for p in external] != ["initial"] * incoming + ["final"] * (
            len(external) - incoming
        ):
            raise ValueError("UMAMI requires initial legs before final legs")
        # The public catalog has already evaluated internal/derived parameters
        # for the artifact's defaults. Reuse those values instead of adding a
        # second symbolic evaluator here (the parameter card can omit them).
        process_defaults = {
            **defaults,
            **{
                str(p["name"]): (
                    _finite(p["default_real"], "parameter"),
                    _finite(p.get("default_imaginary", 0.0), "parameter"),
                )
                for p in _records(process.physics.get("model_parameters"))
            },
        }
        masses = [
            _mass(particles[pdg], parameters, process_defaults)
            for pdg in process.external_pdgs
        ]
        # The available helicity set, not its enumeration order.
        helicity_domain = tuple(
            sorted(
                tuple(h["values"]) for h in _records(process.physics.get("helicities"))
            )
        )
        signature = (
            len(external),
            incoming,
            process.color_accuracy,
            tuple(masses),
            helicity_domain,
        )
        home = place(signature, (process, None), masses)
        resonant = bool(
            process.physics.get("extensions", {}).get("s_channel_resonances")
        )
        for member in process.group_members:
            # A member's legs carry its own masses; a member whose relabelling
            # moves unequal masses needs a provider of its own.
            relation, _, rho = _member_permutation(
                member, len(external), incoming, resonant
            )
            member_masses = [
                _mass(particles[int(pdg)], parameters, process_defaults)
                for pdg in member.pdgs
            ]
            # a crossed member's own helicities: lambda_M[pi_r] = rho_r lambda_T[r]
            domain = tuple(
                sorted(
                    tuple(_relabelled(_signed(v, rho), relation))
                    for v in helicity_domain
                )
            )
            place(
                (*signature[:3], tuple(member_masses), domain),
                (process, member),
                member_masses,
                home,
            )
    documents = []
    for index, (_, sources, masses) in enumerate(groups):
        provider_id = f"p{index}"
        documents.append(
            _build_provider(
                provider_id,
                sources,
                masses,
                compiled_model,
                particles,
                parameters,
                len(groups) == 1,
            )
        )
        documents[-1]["provider"]["artifact_id"] = artifact_id
    return tuple(documents)


def _build_provider(provider_id, sources, masses, model, particles, parameters, single):
    first_external = _records(sources[0][0].physics["external_particles"])
    count = len(first_external)
    incoming = sum(p["role"] == "initial" for p in first_external)
    identity = list(range(count))
    assumptions = [
        "identical-final-particle permutation-invariant observables and cuts",
        "final-state flavour-blind observables and cuts",
    ]
    if any(member is not None for _, member in sources):
        assumptions.append(FLAVOR_BLIND_ASSUMPTION)
    data: dict[str, Any] = {
        "kind": "pyamplicol-umami-metadata",
        # 6: interned helicity exports and columnar helicity mappings
        "schema_version": 6,
        "provider": {
            "id": provider_id,
            "library": "libumami.so" if single else f"libumami_{provider_id}.so",
            "particle_count": count,
            "incoming_count": incoming,
            "masses": [m[1] for m in masses],
            "mass_parameters": [m[0] for m in masses],
            "color_accuracy": sources[0][0].color_accuracy,
        },
        "grouping": {"assumptions": assumptions},
        "channels": [],
        "pdg_ids": _InternTable(),
        "color_orders": _InternTable(),
        "color_flows": _InternTable(),
        "helicities": _InternTable(),
        # the helicity groups and mappings of the process entries, by index
        "helicity_groups": _InternTable(),
        "helicity_mappings": _InternTable(),
        # the exported helicities of the runtimes, and the mappings' helicity ids
        "helicity_exports": _InternTable(),
        "helicity_ids": _InternTable(),
        "runtime_processes": [],
        "aliases": [],
        "xml_header": (
            '<generator name="pyAmpliCol">UMAMI artifact provider</generator>'
        ),
    }
    structural_representatives: dict[str, dict] = {}
    helicity_domains: dict[tuple, tuple] = {}
    orbit_entries: dict[tuple, tuple[list[tuple[dict, list[int]]], list[int], dict]] = {}
    channel_patterns: dict[tuple, list[int]] = {}
    leg_masses = data["provider"]["masses"]
    # (order, resonances) of every phase-space channel, and the exported
    # contributions with the channels integrating them and coloured resonances
    phasespace_channels: dict[tuple, dict] = {}
    selectors: list[tuple[dict, tuple, list[tuple], list[dict]]] = []
    physical_count = 0
    runtime_helicities: list[list[list[int]]] = []
    runtime_indices: dict[str, int] = {}
    for process, group_member in sources:
        physics = process.physics
        external = _records(physics["external_particles"])
        labels = {int(p["label"]): i for i, p in enumerate(external)}
        helicities = _records(physics.get("helicities"))
        if process.process_id not in runtime_indices:
            runtime_indices[process.process_id] = len(data["runtime_processes"])
            alpha_s_name = _alpha_s_name(model, physics, parameters)
            data["runtime_processes"].append(
                {
                    "id": process.process_id,
                    "expression": process.expression,
                    "pdgs": list(process.external_pdgs),
                    "color_accuracy": process.color_accuracy,
                    "alpha_s_parameter": alpha_s_name,
                    # ME(alpha_s) = (alpha_s / alpha_s_0)^power ME(alpha_s_0)
                    "alpha_s_power": _alpha_s_power(physics, alpha_s_name),
                    "parameters": [
                        {
                            **p,
                            **_slha_reference(parameters.get(p["name"], {})),
                            "is_complex": (
                                parameters.get(p["name"], {}).get("parameter_type")
                                == "complex"
                                or p.get("kind") == "coupling"
                                or p.get("default_imaginary", 0.0) != 0.0
                            ),
                        }
                        for p in _records(physics.get("model_parameters"))
                    ],
                    "helicity_ids": [h["id"] for h in helicities],
                    "coverage": dict(physics.get("coverage", {})),
                }
            )
            data["aliases"].extend(
                {"process_id": process.process_id, **dict(a)} for a in process.aliases
            )
            runtime_helicities.append([list(h["values"]) for h in helicities])
        process_index = runtime_indices[process.process_id]
        source_id, pdgs = process.process_id, process.external_pdgs
        relation = sigma = rho = None
        # Flavour-union templates evaluate every source as an assignment: the
        # template is 0, its union members follow in process-groups order.
        union_ids = {
            m.process_id: index
            for index, m in enumerate(
                (m for m in process.group_members if m.patterns is not None), 1
            )
        }
        assignment = None
        if union_ids:
            if group_member is None:
                # all patterns, as an all-same-flavour member: both merge into one entry
                rules = process.union_pattern_count
                assignment = (
                    0,
                    process.process_id,
                    ("template",)
                    if rules is None
                    else (tuple(range(rules)), (1,) * rules, Fraction(1), False),
                )
            elif group_member.patterns is None:
                raise ValueError(
                    f"UMAMI flavour-union template {process.process_id!r} has the "
                    f"non-union member {group_member.process_id!r}"
                )
            else:
                assignment = (
                    union_ids[group_member.process_id],
                    group_member.process_id,
                    (
                        tuple(group_member.patterns),
                        tuple(group_member.pattern_signs or ()),
                        group_member.factor,
                        group_member.conjugated,
                    ),
                )
        color_axis = {
            str(c["id"]): i
            for i, c in enumerate(_records(physics.get("color_components")))
        }
        # the source's flavours in runtime slots
        slot_pdgs = list(process.external_pdgs)
        if group_member is not None:
            slot_pdgs = [int(group_member.pdgs[p]) for p in group_member.permutation]
        if group_member is not None:
            # Representative leg r is the member's leg relation[r]: helicity
            # values and colour tags move with it, momenta through the runtime.
            relation, sigma, rho = _member_permutation(
                group_member,
                count,
                incoming,
                bool(physics.get("extensions", {}).get("s_channel_resonances")),
            )
            source_id, pdgs = group_member.process_id, tuple(group_member.pdgs)
            helicities = [
                {**h, "values": _relabelled(_signed(h["values"], rho), relation)}
                for h in helicities
            ]
        # Helicity values in the input leg order, interned per contribution
        # once its final-state legs are relabelled to the channel.
        helicity_groups: dict[str, list[list[int]]] = {}
        helicity_mappings = []
        helicity_cache: dict[tuple, tuple] = {}
        for h in helicities:
            key = str(h.get("representative_id", h["id"]))
            helicity_groups.setdefault(key, []).append(list(h["values"]))
            helicity_mappings.append(
                {
                    "helicity": list(h["values"]),
                    "representative_id": h.get("representative_id", h["id"]),
                    "coefficient": h.get("coefficient", 1.0),
                    "structural_zero": h.get("structural_zero", False),
                }
            )
        replay = _safe_replay(process)
        domain_of = _HelicityDomains(helicities, helicity_domains)
        sectors_by_word = {_word(sector): sector for sector in process.color_sectors}
        sectors_by_id = {
            _sector_flow_id(sector): sector for sector in process.color_sectors
        }
        roles = _roles(pdgs, incoming, particles)
        resonances = [
            (
                int(r["pdg"]),
                frozenset(labels[int(label)] for label in r["labels"]),
                int(r["color"]),
            )
            for r in _records(
                physics.get("extensions", {}).get("s_channel_resonances", ())
            )
        ]
        if relation is not None:
            resonances = [
                (pdg, frozenset(relation[slot] for slot in legs), color)
                for pdg, legs, color in resonances
            ]
        required = frozenset(
            (int(r["pdg"]), frozenset(labels[int(label)] for label in r["labels"]))
            for r in _records(
                physics.get("extensions", {}).get("s_channel_resonances", ())
            )
            if r.get("required")
        )
        if relation is not None:
            required = frozenset(
                (pdg, frozenset(relation[slot] for slot in legs))
                for pdg, legs in required
            )
        mappable, coloured, unmapped = _classify_resonances(resonances, roles)
        configurations, complete = _configurations(mappable)
        if not complete and process.color_accuracy == "lc":
            _LOGGER.warning(
                "%s: only the first %d s-channel resonance configurations are "
                "followed by the [amplicol] phase space",
                source_id,
                len(configurations),
            )
        # the legs of a complete colour line in some colour order of the process
        line_legs = set()
        colors = sorted(
            _records(physics.get("color_components")),
            key=lambda color: tuple(color.get("word", ())),
        )
        for color in colors:
            physical_count += 1
            color_id = str(color["id"])
            contracted = process.color_accuracy != "lc"
            word = tuple(int(v) for v in color.get("word", ()))
            sector = sectors_by_id.get(color_id, sectors_by_word.get(word))
            traces = _closed_traces(sector)
            if traces:
                # The public word of a closed-trace flow lists its open-line
                # word and then its traces (the ID's labels): take the open
                # part from the sector.
                word = _word(sector)
            # A closed-trace flow orders its legs open words first, then its
            # traces.
            full_word = (*word, *(label for trace in traces for label in trace))
            order = [labels[label] for label in full_word]
            order += [i for i in identity if i not in order]
            order = list(_permutation(order, count))
            flow = (
                None
                if contracted
                else [list(pair) for pair in process.color_flows[color_id]]
                if process.color_flows is not None
                else _color_flow(word, external, particles, sector)
            )
            physical_color = None if contracted else color_id
            if relation is not None:
                # Charge conjugation reverses the word and swaps the colour
                # and anticolour tags of every leg.
                word_slots = [relation[slot] for slot in order[: len(full_word)]]
                if group_member.conjugated:
                    word_slots.reverse()
                order = word_slots + [i for i in identity if i not in word_slots]
                if flow is not None:
                    if group_member.conjugated:
                        flow = [pair[::-1] for pair in flow]
                    if sigma is not None:
                        # tags reversed at template-initial slots: reverse those
                        # of the slots that change sides, so member-initial ones
                        flow = [
                            pair[::-1] if sign < 0 else pair
                            for pair, sign in zip(flow, sigma, strict=True)
                        ]
                    flow = _relabelled(flow, relation)
                    if traces:
                        # Conjugation reverses each trace's orientation too.
                        member_traces = [
                            tuple(reversed(trace)) if group_member.conjugated else trace
                            for trace in traces
                        ]
                        open_word = (
                            tuple(reversed(word)) if group_member.conjugated else word
                        )
                        physical_color = _relabelled_flow_id(
                            open_word,
                            member_traces,
                            functools.partial(
                                _member_label, external, relation, labels
                            ),
                        )
                    else:
                        physical_color = _flow_id(
                            [int(external[slot]["label"]) for slot in word_slots]
                        )
            color_index = (
                None if flow is None else _intern_rows(data["color_flows"], flow)
            )
            if flow is not None:
                coloured_slots = [slot for slot in order if roles[slot] != 1]
                blocks = _line_blocks(coloured_slots, roles) if coloured_slots else None
                line_legs.update(frozenset(block) for block in blocks or ())
            rep_color, perm = replay.get(color_id, (color_id, tuple(identity)))
            if assignment is not None and (
                any(slot_pdgs[perm[slot]] != slot_pdgs[slot] for slot in identity)
                or (
                    sigma is not None
                    and any(
                        (relation[perm[slot]] < incoming) != (relation[slot] < incoming)
                        for slot in identity
                    )
                )
            ):
                # A replay exchanging slots of different member flavours, or of
                # different member sides (crossing), is no symmetry of the member:
                # its own flow, computed by union templates.
                if color.get("computed") is False:
                    raise ValueError(
                        f"UMAMI flavour-union member {source_id!r} needs the "
                        f"uncomputed flow {color_id!r} of its template"
                    )
                rep_color, perm = color_id, tuple(identity)
            if (
                assignment is not None
                and assignment[0]
                and process.union_pattern_pairs is not None
                and not _replay_keeps_signs(
                    perm,
                    process.union_pattern_pairs,
                    assignment[2][0],
                    assignment[2][1],
                )
            ):
                # Signs apply as stored only if the replay fixes the selection.
                raise ValueError(
                    f"UMAMI flavour-union member {source_id!r}: the replay of flow "
                    f"{color_id!r} does not map its signed pattern selection to itself"
                )
            runtime = {
                "process_index": process_index,
                "process_id": process.process_id,
                "color_id": None if contracted else rep_color,
                "color_index": 0 if color_index is None else color_index,
                "permutation": list(perm),
                "factor": 1.0,
            }
            if assignment is not None:
                # The runtime applies the member factor; flows are selected per point.
                runtime.update(
                    assignment=assignment[0],
                    assignment_key=assignment[1],
                    color_axis=0 if contracted else color_axis[rep_color],
                    _assignment_class=assignment[2],
                )
            semantic_key = (process.structural_keys or {}).get(color_id)
            if semantic_key and assignment is None:
                if semantic_key in structural_representatives:
                    runtime = dict(structural_representatives[semantic_key])
                else:
                    # The proof key already includes normalization and colour
                    # contraction; exact cross-flavour equality needs no cuts.
                    structural_representatives[semantic_key] = dict(runtime)
            if relation is not None:
                runtime = {
                    **runtime,
                    "permutation": [relation[slot] for slot in runtime["permutation"]],
                    "factor": runtime["factor"]
                    * (1.0 if assignment is not None else float(group_member.factor)),
                }
                if sigma is not None:
                    # runtime[j] = sigma_j input[permutation[j]]; rho is applied to
                    # the exported helicities and dropped
                    if _side_signs(runtime["permutation"], incoming) != sigma:
                        raise ValueError(
                            f"UMAMI crossed member {source_id!r}: the gather "
                            "permutation disagrees with its momentum signs"
                        )
                    runtime["momentum_signs"] = list(sigma)
                    runtime["_helicity_signs"] = rho
            member = {
                "process_id": source_id,
                "pdgs": list(pdgs),
                "color_id": physical_color,
                "color_flows": color_index,
                "runtime": dict(runtime),
                "factor": 1.0,
            }
            orbit_key, aligned_order = _identical_orbit(
                order,
                flow,
                pdgs,
                incoming,
                helicities,
                len(word),
                domain_of=domain_of,
            )

            orbit = (source_id, orbit_key)
            if orbit in orbit_entries:
                copies, representative_order, representative_runtime = (
                    orbit_entries[orbit]
                )
                # Evaluate each physical member through the exported entry,
                # independently of any additional internal runtime reuse.
                slots = dict(zip(representative_order, aligned_order, strict=True))
                member["runtime"] = {
                    **representative_runtime,
                    "permutation": [
                        slots[i] for i in representative_runtime["permutation"]
                    ],
                }
                for entry, relabel in copies:
                    pdg_index = _intern(
                        data["pdg_ids"], _relabelled(list(pdgs), relabel)
                    )
                    _add_terms(entry, [{"pdg_ids": pdg_index, "factor": 1.0}])
                copies[0][0]["members"].append(member)
                continue
            # The phase-space channels integrating the contribution: its own
            # colour order and its partners, in the physical legs.
            partners = _unique_partners(
                [(order, ())]
                if flow is None
                else _phasespace_partners(
                    [slot for slot in order if roles[slot] != 1],
                    [slot for slot in order if roles[slot] == 1],
                    roles,
                    configurations,
                    required,
                ),
                incoming,
                leg_masses,
            )
            classes = _leg_classes(pdgs, roles)
            copies = []
            for index, (partner_order, configuration) in enumerate(partners):
                # One exported copy per channel, its final-state legs relabelled
                # so that the channel is the canonical one of its pattern; members
                # keep physical labels and are listed by the first copy only.
                pattern, rotated = _channel_pattern(
                    partner_order, incoming, leg_masses, classes
                )
                position = {slot: i for i, slot in enumerate(rotated)}
                channel_key = (
                    pattern,
                    tuple(
                        sorted(
                            (tuple(sorted(position[slot] for slot in legs)), abs(pdg))
                            for pdg, legs in configuration
                        )
                    ),
                )
                representative = channel_patterns.setdefault(channel_key, rotated)
                relabel = list(identity)
                for slot, target in zip(rotated, representative, strict=True):
                    relabel[slot] = target
                entry = _exported_entry(
                    data,
                    relabel,
                    member if index == 0 else None,
                    (pdgs, order, flow, runtime),
                    helicity_groups,
                    helicity_mappings,
                    helicity_cache,
                )
                # Its own channel first: the copy is weighted by its density
                # over those of all its partners, in the copy's legs.
                keys = [
                    _phasespace_key(
                        other_order,
                        other_configuration,
                        relabel,
                        incoming,
                        leg_masses,
                        phasespace_channels,
                    )
                    for other_order, other_configuration in [
                        partners[index],
                        *partners[:index],
                        *partners[index + 1 :],
                    ]
                ]
                # not followed by the channels: the launch rejects those that go
                # on shell
                colored_resonances = (
                    []
                    if flow is None
                    else [
                        {
                            "pdg": pdg,
                            "legs": sorted(relabel[slot] for slot in legs),
                            "color": color,
                        }
                        for pdg, legs, color in coloured
                    ]
                )
                selectors.append((entry, channel_key, keys, colored_resonances))
                copies.append((entry, relabel))
            orbit_entries[orbit] = (copies, aligned_order, runtime)
        unmapped += [
            (pdg, legs)
            for pdg, legs in mappable
            if legs not in line_legs and any(roles[slot] != 1 for slot in legs)
        ]
        if unmapped and process.color_accuracy == "lc":
            _LOGGER.warning(
                "%s: the [amplicol] phase space does not follow the s-channel "
                "resonances %s, which decay to coloured and colourless particles "
                "or not to one complete colour line",
                source_id,
                ", ".join(
                    f"{pdg} > {' '.join(str(pdgs[slot]) for slot in sorted(legs))}"
                    for pdg, legs in sorted(
                        unmapped, key=lambda r: (r[0], sorted(r[1]))
                    )
                ),
            )
    _group_phasespace_channels(data, selectors, phasespace_channels)
    _merge_flavour_orbits(data)
    _canonical_order(data)
    for entry in (e for c in data["channels"] for e in c["processes"]):
        for runtime in [entry["runtime"], *(m["runtime"] for m in entry["members"])]:
            runtime.pop("_assignment_class", None)
    _export_helicities(data, runtime_helicities)
    # schema 6 runtime records may carry momentum_signs (as schema 5)
    for entry in (e for c in data["channels"] for e in c["processes"]):
        for runtime in [entry["runtime"], *(m["runtime"] for m in entry["members"])]:
            runtime.pop("_helicity_signs", None)
    alpha_names = {p["alpha_s_parameter"] for p in data["runtime_processes"]}
    data["provider"]["alpha_s_parameter"] = (
        next(iter(alpha_names)) if len(alpha_names) == 1 else None
    )
    data["provider"]["supports_alpha_s"] = all(name is not None for name in alpha_names)
    data["provider"]["helicity_count"] = max(
        (len(p["helicity_ids"]) for p in data["runtime_processes"]), default=0
    )
    data["provider"]["color_count"] = max(1, len(data["color_flows"]))
    data["grouping"]["physical_contributions"] = physical_count
    data["grouping"]["exported_contributions"] = sum(
        len(c["processes"]) for c in data["channels"]
    )

    # Convert to plain lists; the interning indices are only needed while building.
    for name in (
        "pdg_ids",
        "color_orders",
        "color_flows",
        "helicities",
        "helicity_groups",
        "helicity_mappings",
        "helicity_exports",
        "helicity_ids",
    ):
        data[name] = list(data[name])
    return data


UMAMI_PROVIDER_INDEX_KIND = "pyamplicol-umami-provider-index"
# provider documents are gzip members, deterministic for a given zlib (fixed header);
# level 6: 20x smaller at pp > 6j in 0.3 s, level 9 is 4x slower for 8% less
UMAMI_METADATA_GZIP_LEVEL = 6
# mtime 0, no name, OS 255 as Python >= 3.13 writes it (zlib writes its own OS byte)
UMAMI_GZIP_HEADER = b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\xff"


def _json_payload(path: str, value: Any) -> ApiBundlePayload:
    return ApiBundlePayload(
        path,
        (
            json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False)
            + "\n"
        ).encode(),
        "sdk-metadata",
        "application/json",
    )


def _document_payload(path: str, value: Any, compress: bool) -> ApiBundlePayload:
    payload = _json_payload(path, value)
    if not compress:
        return payload
    member = gzip.compress(payload.content, UMAMI_METADATA_GZIP_LEVEL, mtime=0)
    return ApiBundlePayload(
        path + ".gz",
        UMAMI_GZIP_HEADER + member[len(UMAMI_GZIP_HEADER) :],
        "sdk-metadata",
        "application/gzip",
    )


def decode_umami_metadata(path: str | Path) -> Any:
    """The JSON value of one UMAMI metadata file, gunzipped when named ``*.gz``."""
    data = Path(path).read_bytes()
    if str(path).endswith(".gz"):
        data = gzip.decompress(data)
    return json.loads(data)


def load_umami_documents(root: str | Path) -> list[dict[str, Any]]:
    """The provider documents of an ``API/umami`` directory, in provider order.

    The document is ``metadata.json.gz`` or (older artifacts and uncompressed
    exports) ``metadata.json``; with several providers ``metadata.json`` is an
    index naming each provider's file below ``root``.
    """
    root = Path(root).resolve()
    compressed = root / "metadata.json.gz"
    index = decode_umami_metadata(
        compressed if compressed.is_file() else root / "metadata.json"
    )
    if index.get("kind") != UMAMI_PROVIDER_INDEX_KIND:
        return [index]
    documents = []
    for entry in index["providers"]:
        path = (root / entry["metadata"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"UMAMI metadata path {entry['metadata']!r} leaves {root}")
        documents.append(decode_umami_metadata(path))
    return documents


def umami_bundle_payloads(
    *,
    processes: Sequence[UmamiProcessInput],
    compiled_model: Mapping[str, Any],
    artifact_id: str | None = None,
) -> tuple[ApiBundlePayload, ...]:
    """Create JSON, provider headers and Make variables from one representation."""
    from .umami_c import provider_header

    documents = build_umami_metadata(
        processes=processes,
        compiled_model=compiled_model,
        artifact_id=artifact_id,
    )
    compress = payload_compression()
    payloads = []
    entries = []
    for data in documents:
        provider = data["provider"]
        identifier = provider["id"]
        relative = (
            "metadata.json"
            if len(documents) == 1
            else f"providers/{identifier}/metadata.json"
        )
        payloads.append(_document_payload(f"API/umami/{relative}", data, compress))
        entries.append(
            {
                "id": identifier,
                "metadata": payloads[-1].path.removeprefix("API/umami/"),
                "library": provider["library"],
            }
        )
        payloads.append(
            ApiBundlePayload(
                f"API/umami/provider_{identifier}.h",
                provider_header(data).encode(),
                "api-source",
                "text/x-chdr",
            )
        )
    if len(documents) != 1:
        payloads.append(
            _json_payload(
                "API/umami/metadata.json",
                {
                    "kind": UMAMI_PROVIDER_INDEX_KIND,
                    "schema_version": 1,
                    "providers": entries,
                },
            )
        )
    make = "UMAMI_PROVIDERS := " + " ".join(p["id"] for p in entries) + "\n"
    make += f"UMAMI_SINGLE_PROVIDER := {int(len(documents) == 1)}\n"
    payloads.append(
        ApiBundlePayload(
            "API/umami/providers.mk", make.encode(), "api-build-file", "text/x-makefile"
        )
    )
    return tuple(payloads)


__all__ = [
    "FLAVOR_BLIND_ASSUMPTION",
    "UMAMI_METADATA_GZIP_LEVEL",
    "UMAMI_PROVIDER_INDEX_KIND",
    "UmamiProcessInput",
    "build_umami_metadata",
    "decode_umami_metadata",
    "load_umami_documents",
    "umami_bundle_payloads",
]
