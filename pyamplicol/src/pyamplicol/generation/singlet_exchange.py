# SPDX-License-Identifier: 0BSD
"""Refuse trees whose colour needs a closed gluon trace beside an open line.

A model vertex that joins a colour singlet to gluons alone (the scalar-HEFT
``H g g``, ``H g g g`` and ``H g g g g`` effective interactions) lets a
singlet propagate between a pure-gluon part of a tree and a part that holds a
quark line: ``g g > t t~`` through ``g g -> H* -> t t~``,
``t t~ > t t~ g g``, ``u u~ > z g g`` through ``Z* -> Z H*``. The colour of
such a tree is a product of an open colour line and a separate closed trace
of the gluons, ``delta_ij tr(T^a T^b)``. The colour-flow sectors of this
version are open lines, single traces or singlets, so no sector carries that
product: the compiled and eager modes project it onto the open-line flows
(the squared Higgs term of ``g g > t t~`` came out 14/9 times too large),
the recurrence and on-the-fly modes drop it. Until the sectors exist,
generation refuses such a request in every mode, before any lowering.

The check is colour-blind and runs only for models with such a vertex. It
follows the singlet lines such a vertex emits (through colour-singlet
currents only, so an external Higgs at the vertex is not one) and asks
whether, within the coupling-order limits, one of them joins two leg sets
whose colour no sector of the lane carries: a quark-free gluon group and a
quark line (every mode), two gluon groups (every mode), or two parts with
quark lines (the eager mode and the Born of a loop request, which do not
build these trees: also with no external gluon, ``u u~ > d d~ t t~``; the
compiled mode builds them as colour singlets closing a cycle of complete
lines, ``ColorEngine._singlet_cycle_labels``). The trees decide, not the
external legs.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations

from ..api.errors import GenerationError
from ..models.base import Model
from ..processes.ir import CanonicalProcessIR

_ADJOINT = 8
# The execution modes that build their trees by the generic DAG.
_DAG_MODES = frozenset({"compiled", "eager", None})
# Those that do not build a singlet joining two quark lines through a vertex
# with gluons alone: the eager mode, and the Born of a loop request (None).
_QUARK_LINE_EXCHANGE_REFUSED = frozenset({"eager", None})


class SingletExchangeColourError(GenerationError):
    """A tree needs an open colour line times a closed gluon trace."""


def _colour(model: Model, pdg: int) -> int | None:
    try:
        return int(model.color_rep(int(pdg)))
    except (KeyError, NotImplementedError, TypeError, ValueError):
        return None


def _gluon_singlet_vertices(model: Model) -> tuple[object, ...]:
    """The model vertices with one colour singlet and coloured legs that are
    all adjoint or auxiliary (no fundamental-like representation)."""

    found = []
    for vertex in model.vertices:
        reps = [_colour(model, pdg) for pdg in vertex.particles]
        if any(rep is None for rep in reps):
            continue
        singlets = sum(1 for rep in reps if rep == 1)
        coloured = [rep for rep in reps if rep != 1]
        if (
            singlets == 1
            and len(coloured) == 2
            and all(abs(rep) == _ADJOINT for rep in coloured)
        ):
            found.append(vertex)
    return tuple(found)


def _within(orders: Mapping[str, int], limits: Mapping[str, int] | None) -> bool:
    if not limits:
        return True
    return all(orders.get(name, 0) <= limit for name, limit in limits.items())


def _add(left: Mapping[str, int], right: Mapping[str, int]) -> dict[str, int]:
    total = dict(left)
    for name, value in right.items():
        total[name] = total.get(name, 0) + value
    return total


@dataclass(frozen=True)
class _Analysis:
    remedy: str
    # Gluon label groups on the quark-free side of a singlet exchange with a
    # quark line: each needs a closed trace beside the open lines.
    trace_groups: frozenset[tuple[int, ...]]
    # Gluon labels of a singlet exchanged between two quark-free gluon groups.
    two_traces: tuple[int, ...] | None
    # A singlet from a vertex with gluons alone between two quark lines.
    quark_line_exchange: bool
    # A singlet closed from external gluons alone (a closed trace) between
    # parts that both hold open lines (g g > H > Z Z > u u~ d d~): two or
    # more open lines beside a closed trace.
    lines_beside_trace: bool = False


def _analyse(
    process: CanonicalProcessIR,
    *,
    model: Model,
    max_coupling_orders: Mapping[str, int] | None,
) -> _Analysis | None:
    singlet_vertices = _gluon_singlet_vertices(model)
    if not singlet_vertices:
        return
    # The orders every such vertex carries (HIG for the scalar HEFT; the
    # H g g g vertex also carries QCD, which must not be named).
    order_sets = [
        {
            str(name).upper()
            for name, value in model.vertex_coupling_orders(vertex)
            if value
        }
        for vertex in singlet_vertices
    ]
    carried = [orders for orders in order_sets if orders]
    vertex_orders = sorted(set.intersection(*carried)) if carried else []
    remedy = (
        " ".join(f"max_coupling_orders {{ {name} = 0 }}" for name in vertex_orders)
        if vertex_orders
        else "a zero limit on the coupling order of that vertex"
    )
    legs = tuple(process.legs)
    pdgs: list[int] = []
    for leg in legs:
        if leg.outgoing_pdg is None:
            return
        pdgs.append(int(leg.outgoing_pdg))
    reps = [_colour(model, pdg) for pdg in pdgs]
    if any(rep is None for rep in reps):
        return
    open_legs = [index for index, rep in enumerate(reps) if rep not in (1, _ADJOINT)]
    gluon_legs = [index for index, rep in enumerate(reps) if rep == _ADJOINT]
    # The vertex can sit on internal gluons alone (two virtual gluons of two
    # quark lines fusing into the singlet, u u~ > d d~ t t~): the trees
    # decide, not the external gluons. Without a coloured leg there is no
    # colour to misrepresent.
    if not gluon_legs and len(open_legs) < 4:
        return
    limits = (
        {str(name).upper(): int(value) for name, value in max_coupling_orders.items()}
        if max_coupling_orders
        else None
    )
    marked = {
        (int(vertex.kind), tuple(vertex.particles)) for vertex in singlet_vertices
    }
    count = len(legs)
    full = (1 << count) - 1
    # reach[mask]: {species: {(coupling orders, on the singlet line of a
    # singlet-gluons vertex, that singlet closed from external gluons
    # alone)}} of the currents that cover exactly the legs in mask
    # (colour-blind, within the limits).
    Entry = tuple[tuple[tuple[str, int], ...], bool, bool]
    reach: dict[int, dict[int, set[Entry]]] = {}
    for index, pdg in enumerate(pdgs):
        reach[1 << index] = {pdg: {((), False, False)}}
    open_mask = sum(1 << index for index in open_legs)
    for size in range(2, count):
        for chosen in combinations(range(count), size):
            mask = sum(1 << index for index in chosen)
            currents: dict[int, set[Entry]] = {}
            low = mask & -mask
            sub = (mask - 1) & mask
            while sub:
                # Each unordered split once: the left side holds the lowest leg.
                if sub & low:
                    left_currents = reach.get(sub, {})
                    right_currents = reach.get(mask ^ sub, {})
                    # The vertex's inputs hold no open line: a singlet it
                    # emits closes a trace of external gluons.
                    quark_free_inputs = not mask & open_mask
                    for left, left_entries in left_currents.items():
                        for right, right_entries in right_currents.items():
                            for a, b, a_entries, b_entries in (
                                (left, right, left_entries, right_entries),
                                (right, left, right_entries, left_entries),
                            ):
                                for vertex in model.vertices_accepting(a, b):
                                    own = {
                                        str(name).upper(): int(value)
                                        for name, value in model.vertex_coupling_orders(
                                            vertex
                                        )
                                    }
                                    through = (
                                        int(vertex.kind),
                                        tuple(vertex.particles),
                                    ) in marked
                                    result = int(vertex.particles[2])
                                    # The flag follows the singlet line the
                                    # vertex emits: a colour-singlet result
                                    # of such a vertex, or of colour-singlet
                                    # inputs one of which carries it. A
                                    # coloured current drops it (an external
                                    # Higgs at the vertex, u c > u c g h).
                                    singlet_result = _colour(model, result) == 1
                                    a_singlet = _colour(model, a) == 1
                                    b_singlet = _colour(model, b) == 1
                                    for x, x_through, x_closed in a_entries:
                                        for y, y_through, y_closed in b_entries:
                                            total = _add(_add(dict(x), dict(y)), own)
                                            if _within(total, limits):
                                                from_a = a_singlet and x_through
                                                from_b = b_singlet and y_through
                                                carried = singlet_result and (
                                                    through or from_a or from_b
                                                )
                                                closed = carried and (
                                                    (through and quark_free_inputs)
                                                    or (from_a and x_closed)
                                                    or (from_b and y_closed)
                                                )
                                                currents.setdefault(result, set()).add(
                                                    (
                                                        tuple(sorted(total.items())),
                                                        carried,
                                                        closed,
                                                    )
                                                )
                sub = (sub - 1) & mask
            if currents:
                reach[mask] = currents
    gluon_mask = sum(1 << index for index in gluon_legs)
    trace_groups: set[tuple[int, ...]] = set()
    two_traces: tuple[int, ...] | None = None
    quark_line_exchange = False
    lines_beside_trace = False
    for mask, currents in reach.items():
        complement = full ^ mask
        if mask > complement:
            continue  # each split once
        other = reach.get(complement, {})
        for species, entries in currents.items():
            if _colour(model, species) != 1:
                continue
            for partner in (species, -species):
                for x, x_through, x_closed in entries:
                    for y, y_through, y_closed in other.get(partner, ()):
                        if not (x_through or y_through) or not _within(
                            _add(dict(x), dict(y)), limits
                        ):
                            continue
                        sides = (mask, complement)
                        quark_free = [side for side in sides if not side & open_mask]
                        gluon_sides = [side for side in quark_free if side & gluon_mask]
                        labels = [
                            tuple(
                                int(process.legs[index].label)
                                for index in gluon_legs
                                if side & (1 << index)
                            )
                            for side in gluon_sides
                        ]
                        if len(gluon_sides) == 2:
                            two_traces = labels[0] + labels[1]
                        elif gluon_sides and len(quark_free) == 1:
                            trace_groups.add(labels[0])
                        elif not quark_free:
                            # Both parts hold open lines. A singlet closed
                            # from external gluons alone (read on either
                            # side) is a closed trace beside those lines; one
                            # from a vertex fed by a quark line joins the
                            # lines through gluons alone.
                            if (x_through and x_closed) or (y_through and y_closed):
                                lines_beside_trace = True
                            else:
                                quark_line_exchange = True
    return _Analysis(
        remedy=remedy,
        trace_groups=frozenset(trace_groups),
        two_traces=two_traces,
        quark_line_exchange=quark_line_exchange,
        lines_beside_trace=lines_beside_trace,
    )


def quark_line_exchange_trees(
    process: CanonicalProcessIR,
    *,
    model: Model,
    max_coupling_orders: Mapping[str, int] | None,
) -> bool:
    """Whether a tree of the request joins two quark lines through a colour
    singlet from a vertex with gluons alone (``d~ d > t~ t g``): its colour
    is a cycle of complete lines that the singlet closes on its own, which
    the compiled colour engine then builds (``ColorEngine`` with
    ``singlet_cycles``)."""

    analysis = _analyse(process, model=model, max_coupling_orders=max_coupling_orders)
    return analysis is not None and analysis.quark_line_exchange


_COMPILED_LEG = re.compile(r"ufo_c_(\d+)\b")
_COMPILED_DUMMY = re.compile(r"ufo_c_(dummy_\w+)")
_UFO_FACTOR = re.compile(r"[A-Za-z_]\w*\((?P<args>-?\d+(?:,-?\d+)*)\)")
_COLOUR_COEFFICIENT = re.compile(r"-?\d+(?:\.\d+)?(?:/\d+)?")


def _top_level_factors(expression: str) -> list[str] | None:
    """The factors of a product, split at ``*`` outside parentheses; None for
    a sum of structures."""

    factors, depth, start = [], 0, 0
    for position, character in enumerate(expression):
        if character == "(":
            depth += 1
        elif character == ")":
            depth -= 1
        elif depth == 0 and character in "+-" and position > start:
            return None
        elif depth == 0 and character == "*":
            factors.append(expression[start:position])
            start = position + 1
    factors.append(expression[start:])
    return factors


def _closed_trace_capacity(colour_expression: str) -> int | None:
    """How many closed traces one colour structure can end: the connected
    groups of its legs, factors joined by their shared contraction indices.
    Legs and contraction indices are read in the compiled form (``ufo_c_1``,
    ``ufo_c_dummy_1_adjoint``) or the UFO one (``1``, ``-1``):
    ``f(1,2,-1)*f(3,4,-1)`` gives 1, ``Identity(1,2)*Identity(3,4)`` gives 2.
    None for anything else (a sum of structures, a factor without indices)."""

    compact = re.sub(r"\s+", "", colour_expression)
    if "+" in compact or ")-" in compact:
        # A sum or difference of terms at any depth: its factors' labels are
        # not one product's, so no bound (the grouping is kept).
        return None
    factors = _top_level_factors(compact) if compact else None
    if not factors:
        return None
    index_sets: list[set[str]] = []
    for factor in factors:
        legs = {f"leg{value}" for value in _COMPILED_LEG.findall(factor)}
        dummies = {f"sum{value}" for value in _COMPILED_DUMMY.findall(factor)}
        if not legs and not dummies:
            match = _UFO_FACTOR.fullmatch(re.sub(r"UFO::(?:\{\}::)?", "", factor))
            if match is not None:
                values = [int(value) for value in match["args"].split(",")]
                legs = {f"leg{value}" for value in values if value > 0}
                dummies = {f"sum{-value}" for value in values if value < 0}
            elif _COLOUR_COEFFICIENT.fullmatch(factor) is not None:
                continue
            else:
                return None
        index_sets.append(legs | dummies)
    groups: list[set[str]] = []
    for indices in index_sets:
        joined = [group for group in groups if group & indices]
        merged = set(indices).union(*joined)
        groups = [group for group in groups if not group & indices] + [merged]
    return sum(1 for group in groups if any(index.startswith("leg") for index in group))


def _trace_closing_interactions(
    model: Model,
) -> tuple[tuple[int, dict[str, int]], ...] | None:
    """(closed traces it can end, coupling orders) of every complete model
    interaction whose coloured legs are gluons beside a colour singlet, or
    None when that cannot be certified from the vertices and the contact
    metadata (a contact step without its certificate or final step, a colour
    structure ``_closed_trace_capacity`` cannot read).

    A trilinear vertex is complete (one trace: ``delta^{ab}``). The steps of a
    decomposed contact (``H g g g``, ``H g g g g``) are not: they join through
    their term's contact-orbit certificate, which carries the term's particles
    and colour structure, and the term's coupling orders sit on its final
    step."""

    def orders_of(vertex) -> dict[str, int]:
        return {
            str(name).upper(): int(value)
            for name, value in model.vertex_coupling_orders(vertex)
        }

    closing = {
        (int(vertex.kind), tuple(vertex.particles))
        for vertex in _gluon_singlet_vertices(model)
    }
    found: list[tuple[int, dict[str, int]]] = []
    # term id -> (certificate, orders of its final step, touches a singlet and gluons)
    terms: dict[int, tuple[object, dict[str, int] | None, bool]] = {}
    for vertex in model.vertices:
        touches = (int(vertex.kind), tuple(vertex.particles)) in closing
        if not model.vertex_is_internal_contact_fragment(vertex):
            if touches:
                found.append((1, orders_of(vertex)))
            continue
        try:
            certificates, steps = model.vertex_contact_orbit_contracts(vertex.kind)
        except (NotImplementedError, ValueError):
            if touches:
                return None
            continue
        if len(certificates) != 1 or not steps:
            if touches:
                return None
            continue
        (certificate,) = certificates
        term_id = int(certificate.term_id)
        _, orders, touched = terms.get(term_id, (certificate, None, False))
        if any(step.stage == "final" for step in steps):
            orders = orders_of(vertex)
        terms[term_id] = (certificate, orders, touched or touches)
    for certificate, orders, touched in terms.values():
        if not touched:
            continue
        capacity = _closed_trace_capacity(str(certificate.color_expression))
        if orders is None or not capacity:
            return None
        found.append((capacity, orders))
    return tuple(found)


def _traces_fit_the_limits(
    interactions: tuple[tuple[int, dict[str, int]], ...] | None,
    max_coupling_orders: Mapping[str, int] | None,
    trace_count: int,
) -> bool:
    """Whether ``trace_count`` closed gluon traces can fit in one tree within
    the coupling-order limits.

    A closed trace's colour ends only at an interaction whose coloured legs are
    gluons beside a colour singlet; one such interaction ends at most as many
    traces as its colour structure has groups of legs, so k traces cost at
    least k times the least order per trace over them (an uncertified model:
    no bound, every grouping is kept and the lanes find its trees)."""

    if not max_coupling_orders or trace_count < 2 or not interactions:
        return True
    for name, limit in max_coupling_orders.items():
        least = min(
            Fraction(orders.get(str(name).upper(), 0), capacity)
            for capacity, orders in interactions
        )
        if trace_count * least > int(limit):
            return False
    return True


def require_representable_singlet_exchange(
    process: CanonicalProcessIR,
    *,
    model: Model,
    max_coupling_orders: Mapping[str, int] | None,
    execution_mode: str | None = None,
    line_trace_sectors: bool = False,
    consumer: str = "tree",
) -> None:
    """Raise ``SingletExchangeColourError`` for a request with such a tree.

    ``execution_mode`` (``"compiled"``, ``"eager"``, or ``None`` for the
    correlated lane and loop Borns, which build compiled trees) also refuses
    the trees those modes drop: a singlet from a vertex with gluons alone
    exchanged between two quark lines (``d d~ > t t~ g``; the eager mode and
    loop Borns, the compiled mode builds them), and a closed
    gluon trace beside two or more open lines (``g g > u u~ d d~`` through
    ``g g > H > Z Z``), which the recurrence and on-the-fly modes serve.
    ``line_trace_sectors``: the lane carries closed gluon traces beside open
    lines, or two or more traces without one (``closed_trace_groupings``), so
    those trees are served. ``consumer``: ``"tree"`` for the tree lanes,
    ``"correlated"`` for the colour-correlated matrix builder, whose refusal
    names that builder and no lane switch (it serves every mode).
    """

    analysis = _analyse(process, model=model, max_coupling_orders=max_coupling_orders)
    if analysis is None:
        return
    remedy = analysis.remedy
    refused_traces = (None if line_trace_sectors else analysis.two_traces) or (
        None
        if line_trace_sectors or not analysis.trace_groups
        else min(analysis.trace_groups)
    )
    if refused_traces is not None and consumer == "correlated":
        raise SingletExchangeColourError(
            f"process {process.process!r} is refused by the colour-correlated "
            "matrix builder: in its trees a colour singlet joins the gluons "
            f"{list(refused_traces)} to the rest through a vertex with gluons "
            "alone, so their colour holds a closed gluon trace, whose "
            "colour-correlated contractions this builder of this version does "
            "not compute. The uncorrelated matrix element of this process is "
            "served in the recurrence, on-the-fly and compiled modes; set "
            f"{remedy} for colour correlators without these trees"
        )
    if refused_traces is not None:
        raise SingletExchangeColourError(
            f"process {process.process!r} is refused; set "
            f"{remedy} to generate it without the trees "
            "in which a colour singlet joins the gluons "
            f"{list(refused_traces)} to the rest through a vertex with "
            "gluons alone: their colour holds a closed "
            "gluon trace beside an open line or another "
            "trace, which the colour sectors of this lane do not carry, so "
            "their value would be wrong"
        )
    if analysis.quark_line_exchange and consumer == "correlated":
        raise SingletExchangeColourError(
            f"process {process.process!r} is refused by the colour-correlated "
            "matrix builder: its trees in which a colour singlet joins two "
            "quark lines through a vertex with gluons alone are not built by "
            "this builder of this version, so its value would be wrong; set "
            f"{remedy} for colour correlators without these trees"
        )
    if analysis.quark_line_exchange and execution_mode in _QUARK_LINE_EXCHANGE_REFUSED:
        where = (
            "in the eager mode"
            if execution_mode == "eager"
            else "as the Born of a loop request"
        )
        served = (
            "Generate it in the compiled, recurrence or on-the-fly mode"
            if execution_mode == "eager"
            else "Its tree is served in the compiled, recurrence and on-the-fly modes"
        )
        raise SingletExchangeColourError(
            f"process {process.process!r} is refused {where}: its "
            "trees in which a colour singlet joins two "
            "quark lines through a "
            "vertex with gluons alone are not built there, "
            f"so its value would be wrong. {served}, or set "
            f"{remedy}"
        )
    if analysis.lines_beside_trace and line_trace_sectors and execution_mode == "eager":
        # The compiled mode carries them.
        raise SingletExchangeColourError(
            f"process {process.process!r} is refused in the {execution_mode} "
            "mode: its trees close external gluons into a colour singlet (a "
            "closed gluon trace) beside two or more open colour lines, which "
            "the eager mode of this version does not carry, so its value would "
            "be wrong. Generate it in the compiled, recurrence or on-the-fly "
            f"mode, or set {remedy}"
        )


def closed_trace_groupings(
    process: CanonicalProcessIR,
    *,
    model: Model,
    max_coupling_orders: Mapping[str, int] | None,
) -> tuple[tuple[tuple[int, ...], ...], ...]:
    """The groupings of external gluons into closed traces that the
    process's trees need beside its open lines: every non-empty set of
    pairwise disjoint quark-free gluon groups of a singlet exchange
    (``build_color_plan(line_trace_partitions=...)``) except the sets that
    cannot fit in one tree within the coupling-order limits
    (``_traces_fit_the_limits``); empty for every process without such a
    tree.

    A request without quark lines whose trees exchange a singlet between two
    gluon groups (``two_traces``) gets every set partition of its gluons into
    two or more groups of two or more: the trees decide which of these
    traces-only sectors are non-zero, so nested exchanges (three or more
    traces) are covered as well."""

    analysis = _analyse(process, model=model, max_coupling_orders=max_coupling_orders)
    if analysis is not None and analysis.two_traces and not analysis.trace_groups:
        gluons = tuple(sorted(int(label) for label in process.adjoint_labels))
        return tuple(
            partition
            for partition in _set_partitions(gluons, minimum_group=2)
            if len(partition) >= 2
        )
    if analysis is None or not analysis.trace_groups:
        return ()
    interactions = _trace_closing_interactions(model) if max_coupling_orders else None
    return disjoint_groupings(
        analysis.trace_groups,
        admit=lambda grouping: _traces_fit_the_limits(
            interactions, max_coupling_orders, len(grouping)
        ),
    )


def disjoint_groupings(
    groups: Iterable[tuple[int, ...]],
    *,
    admit: Callable[[tuple[tuple[int, ...], ...]], bool] | None = None,
) -> tuple[tuple[tuple[int, ...], ...], ...]:
    """Every non-empty set of pairwise disjoint ``groups``, by number of
    groups and then in the lexicographic order of the sorted groups (the
    order of ``itertools.combinations`` over them); with ``admit``, only the
    sets it admits.

    A grouping is extended only by a later group disjoint from the labels it
    already holds, so the cost is the number of groupings times the number
    of groups, not the number of subsets of the groups. ``admit`` must be
    monotone (a set of traces that cannot occur in one tree has no admitted
    superset), so a rejected grouping is not extended."""

    ordered = sorted(set(groups))
    masks = [sum(1 << label for label in group) for group in ordered]
    found: list[tuple[tuple[int, ...], ...]] = []

    def extend(start: int, chosen: tuple[int, ...], used: int) -> None:
        for index in range(start, len(ordered)):
            if masks[index] & used:
                continue
            grouping = (*chosen, index)
            groups_of = tuple(ordered[position] for position in grouping)
            if admit is not None and not admit(groups_of):
                continue
            found.append(groups_of)
            extend(index + 1, grouping, used | masks[index])

    extend(0, (), 0)
    # Depth-first order is lexicographic over all sizes; the stable sort by
    # size keeps it within each size.
    return tuple(sorted(found, key=len))


def _set_partitions(
    labels: tuple[int, ...],
    *,
    minimum_group: int = 1,
) -> list[tuple[tuple[int, ...], ...]]:
    """Every set partition of ``labels`` into groups of at least
    ``minimum_group`` labels, each group sorted, groups ordered by their
    first label, partitions sorted (deterministic order). Each group is
    built from the smallest remaining label, so only valid partitions are
    generated."""

    if not labels:
        return [()]
    first, rest = labels[0], labels[1:]
    result: list[tuple[tuple[int, ...], ...]] = []
    for size in range(minimum_group - 1, len(rest) + 1):
        for mates in combinations(rest, size):
            remaining = tuple(label for label in rest if label not in mates)
            if 0 < len(remaining) < minimum_group:
                continue
            group = (first, *mates)
            result.extend(
                (group, *partition)
                for partition in _set_partitions(remaining, minimum_group=minimum_group)
            )
    return sorted(
        tuple(sorted(tuple(sorted(group)) for group in partition))
        for partition in result
    )
