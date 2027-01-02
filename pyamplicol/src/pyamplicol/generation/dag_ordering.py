# SPDX-License-Identifier: 0BSD
"""Color-order and closure-mask algorithms for generic DAG generation."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
from typing import TYPE_CHECKING

from ..api.errors import GenerationError
from ..color.plan import GenericColorPlan, LCColorSector
from ..models._physics_ir import ContractionIR
from ..models.base import Model, Vertex
from ..processes.ir import CanonicalProcessIR
from .dag_types import CurrentIndex

if TYPE_CHECKING:
    from .dag_color import ColorEngine


def _known_color_representation(model: Model, particle_id: int) -> int | None:
    """Return explicit model colour metadata without guessing from identity."""

    try:
        return int(model.color_rep(int(particle_id)))
    except (KeyError, NotImplementedError, TypeError, ValueError):
        return None


def _known_fermion_statistics(model: Model, particle_id: int) -> bool | None:
    """Return explicit model statistics, or ``None`` when they are unavailable."""

    try:
        return bool(model.is_fermion(int(particle_id)))
    except (KeyError, NotImplementedError, TypeError, ValueError):
        return None


class DiracWeylClosureUnsupported(GenerationError, ValueError):
    """The tree lanes' refusal of a Dirac current closing on a Weyl sink
    (``key`` ``dirac-weyl-closure``, the key the Rust recurrence and
    on-the-fly lanes refuse the class with, ``recurrence::construct``'s
    ``DiracWeylClosureGuard``). A ``ValueError`` as the untyped refusal its
    callers handle. The message starts with ``key``."""

    key = "dirac-weyl-closure"


class VertexOrientationUnavailable(GenerationError, ValueError):
    """The compiled and eager lanes' refusal of a merge whose input order the
    model does not provide (``key`` ``vertex-orientation-unavailable``).

    The DAG compiler meets every pair of currents in both input orders and
    looks a vertex up by its ordered inputs; the colour engine keeps one
    order of a merge (``ColorEngine.ordered_combination_labels``). When the
    order it keeps has no model vertex while the other order has one, the
    term would be dropped without a trace, so the lane refuses instead. The
    recurrence and on-the-fly lanes pair parents in both orders and are not
    affected. Merges of a fermion with an antifermion are exempt: their
    vertices are listed in the fermion-flow order, and the reversed order is
    another colour term, not this one. So are vertices with an auxiliary
    particle (a contact vertex split into two merges, whose orders are
    decided together) and the loop-block DAG, whose colour engine keeps one
    order of a merge by its own rules for exactly the vertices the loop model
    lists (``ColorEngine._loop_block_trace_orientation_allowed``). A
    ``ValueError`` as the untyped refusal its callers handle. The message
    starts with ``key``."""

    key = "vertex-orientation-unavailable"


def _has_auxiliary_role(model: Model, particle_id: int) -> bool:
    """Whether the model marks the particle auxiliary (a contact or
    projection line of the DAG, not an external state); unknown is not."""

    try:
        return model.auxiliary_kind(int(particle_id)) is not None
    except (KeyError, NotImplementedError, TypeError, ValueError):
        return False


def _refuse_unavailable_vertex_orientation(
    model: Model,
    color_engine: ColorEngine,
    left: CurrentIndex,
    right: CurrentIndex,
    vertex: Vertex,
    *,
    color_accuracy: str,
) -> None:
    """Refuse a merge rejected for its input order alone.

    ``vertex`` joins ``left`` and ``right`` in this order and the colour
    engine refused the order. If the model lists the vertex with its inputs
    exchanged, the other split of the same mask yields the term; if it does
    not and the colour engine would keep the exchanged order, no split
    yields it and the amplitude would silently lose it.
    """

    first, second, result = vertex.particles
    if first == second or color_engine.builds_loop_blocks:
        return
    if any(_has_auxiliary_role(model, particle) for particle in vertex.particles):
        return
    if any(
        candidate.particles[2] == result
        for candidate in model.vertices_accepting(
            second, first, color_accuracy=color_accuracy
        )
    ):
        return
    first_fermion = _known_fermion_statistics(model, first)
    second_fermion = _known_fermion_statistics(model, second)
    if first_fermion is None or second_fermion is None:
        return
    if first_fermion and second_fermion:
        return
    exchanged = Vertex(vertex.kind, (second, first, result), vertex.coupling)
    if color_engine.ordered_combination_labels(right, left, exchanged) is None:
        return
    raise VertexOrientationUnavailable(
        f"{VertexOrientationUnavailable.key}: the model lists vertex kind "
        f"{vertex.kind} with inputs ({first}, {second}) -> {result} but not "
        f"with the inputs exchanged ({second}, {first}) -> {result}, and the "
        "colour-ordered merge of the currents with external labels "
        f"{tuple(right.ordered_external_labels)} and "
        f"{tuple(left.ordered_external_labels)} needs that order: the compiled "
        "and eager lanes would drop these diagrams. Use the recurrence or "
        "on-the-fly execution mode, or a model that lists the vertex in both "
        "input orders"
    )


#: The contraction a loop Born DAG records for a Dirac current closing on a
#: Weyl sink (``_direct_contraction_ir`` with ``loop_born``). Its bases name
#: no propagator basis and its one component matches no fermion current, so
#: every tree evaluator refuses the root (the tree lowering validates both);
#: the loop engine reads only the root's coupling orders, colour sector and
#: helicities and closes the Born on its own vertex closure.
DIRAC_WEYL_CLOSURE = ContractionIR(
    name="dirac-weyl-closure",
    left_basis="dirac-weyl-closure",
    right_basis="dirac-weyl-closure",
    coefficients=((1.0, 0.0),),
)


def _direct_contraction_ir(
    model: Model,
    left: CurrentIndex,
    right: CurrentIndex,
    *,
    loop_born: bool = False,
) -> ContractionIR | None:
    """The closure contraction of two colour-compatible currents, or ``None``.

    A fermion current whose line passed a massive fermion, an internal
    propagator or a massive external state, is a Dirac (chirality-0) current,
    while a massless external fermion is a Weyl (chirality +-1) state. A
    vertex with a single chiral projector (every W vertex, Z to neutrinos)
    that takes such a line to a massless fermion makes it a Weyl state again
    (the model's quantum flows, ``CompiledUFOModel._result_chiralities``), so
    the line closes on its massless sink as any Weyl line. A vertex with both
    chiral projections (left- and right-handed couplings) between a massive
    and a massless fermion keeps the Dirac current, which can then reach a
    massless sink. Models install no Dirac-Weyl contraction, so a tree
    closure would silently drop its diagrams; a tree DAG fails closed instead
    (``DiracWeylClosureUnsupported``).

    A loop Born DAG (``loop_born``, ``GenericDAGCompiler`` with
    ``loop_born=True``) records such a closure as a root with the marker
    contraction ``DIRAC_WEYL_CLOSURE``. The loop engine (``loops.v2``) takes
    from its Born DAG the colour plan and, per amplitude root, the coupling
    orders, colour sector and helicities; it never evaluates a root's
    contraction. Its Born amplitude is its own closure of the tree blocks at
    a model vertex holding leg 1 (``assemble._born_block_requests``,
    ``ct_sites.SiteClosure``), whose vertex kernels embed Weyl currents in
    the Dirac basis, so a line that joins massive and massless fermions
    through a chiral vertex needs no Dirac-Weyl contraction there. Recording
    the root keeps its orders and sector (g b > t w- with a massless b has
    no other root).
    """

    contraction = model.direct_contraction_ir(
        left.particle_id,
        right.particle_id,
        left_chirality=left.chirality,
        right_chirality=right.chirality,
    )
    if (
        contraction is None
        and (left.chirality == 0) != (right.chirality == 0)
        and model.direct_contraction_ir(left.particle_id, right.particle_id) is not None
    ):
        if loop_born:
            return DIRAC_WEYL_CLOSURE
        raise DiracWeylClosureUnsupported(
            f"{DiracWeylClosureUnsupported.key}: a Dirac (chirality-0) current "
            f"cannot close on a Weyl (chirality {left.chirality or right.chirality}) "
            "current: "
            f"particles {left.particle_id} and {right.particle_id}, external "
            f"labels {left.external_labels} and {right.external_labels}; a "
            "fermion line that joins massive and massless fermions through a "
            "vertex with both chiral projections (left- and right-handed "
            "couplings; a single chiral projector makes the line a Weyl state "
            "again) has no Dirac-Weyl closure contraction. Keep the light "
            "fermion massive in the tree model (the default restriction with "
            "its mass fixed to zero) or use the loop engine, whose Born closes "
            "at a vertex"
        )
    return contraction


def _sector_group_indices_for_label(
    sector: LCColorSector,
    label: int,
) -> tuple[int, ...]:
    return tuple(
        index
        for index, group in enumerate(sector.line_label_groups)
        if label in set(group)
    )


def _line_positions(labels: Iterable[int], order: tuple[int, ...]) -> tuple[int, ...]:
    positions = {label: index for index, label in enumerate(order)}
    return tuple(positions[label] for label in labels if label in positions)


def _labels_projected_to_word(
    labels: Iterable[int],
    word: tuple[int, ...],
) -> tuple[int, ...]:
    word_labels = set(word)
    return tuple(label for label in labels if label in word_labels)


def _positions_contiguous(positions: tuple[int, ...]) -> bool:
    if not positions:
        return True
    return positions == tuple(range(positions[0], positions[-1] + 1))


def _word_contains_ordered_segment(
    word: tuple[int, ...],
    segment: tuple[int, ...],
) -> bool:
    if not segment or len(segment) > len(word):
        return False
    width = len(segment)
    return any(
        tuple(word[start : start + width]) == segment
        for start in range(len(word) - width + 1)
    )


def _ordered_combination_matches_word(
    left_labels: Iterable[int],
    right_labels: Iterable[int],
    word: tuple[int, ...],
) -> bool:
    return _ordered_combination_segment(left_labels, right_labels, word) is not None


def _closure_combination_matches_word(
    left_labels: Iterable[int],
    right_labels: Iterable[int],
    word: tuple[int, ...],
) -> bool:
    """Return whether two endpoint label sets close one colour word.

    Intermediate current construction must preserve the actual line order because
    it fixes where colour-singlet insertions may attach.  Final closure is
    different: the sink current can be oriented opposite to the sector's primary
    colour word, while still representing the same contiguous endpoint segment.
    Closure therefore checks contiguity of the projected coloured label sets, not
    their internal iteration order.
    """

    left_positions = tuple(sorted(_line_positions(left_labels, word)))
    right_positions = tuple(sorted(_line_positions(right_labels, word)))
    if not left_positions or not right_positions:
        return False
    if set(left_positions) & set(right_positions):
        return False
    union = tuple(sorted((*left_positions, *right_positions)))
    return (
        _positions_contiguous(left_positions)
        and _positions_contiguous(right_positions)
        and _positions_contiguous(union)
    )


def _shared_single_trace_closure_matches_word(
    left_labels: Iterable[int],
    right_labels: Iterable[int],
    word: tuple[int, ...],
) -> bool:
    left_projected = _labels_projected_to_word(left_labels, word)
    right_projected = _labels_projected_to_word(right_labels, word)
    return (*left_projected, *right_projected) == word


def _shared_lc_closure_matches_word(
    left_labels: Iterable[int],
    right_labels: Iterable[int],
    word: tuple[int, ...],
) -> bool:
    left_projected = _labels_projected_to_word(left_labels, word)
    right_projected = _labels_projected_to_word(right_labels, word)
    if not left_projected or not right_projected:
        return False
    return (*left_projected, *right_projected) == word


def _ordered_combination_segment(
    left_labels: Iterable[int],
    right_labels: Iterable[int],
    word: tuple[int, ...],
) -> tuple[int, ...] | None:
    left_positions = _line_positions(left_labels, word)
    right_positions = _line_positions(right_labels, word)
    if not left_positions and not right_positions:
        return ()
    if not left_positions or not right_positions:
        positions = left_positions or right_positions
        if not _positions_contiguous(positions):
            return None
        return tuple(word[positions[0] : positions[-1] + 1])
    union = tuple(sorted((*left_positions, *right_positions)))
    if (
        _positions_contiguous(left_positions)
        and _positions_contiguous(right_positions)
        and _positions_contiguous(union)
        and max(left_positions) < min(right_positions)
    ):
        return tuple(word[union[0] : union[-1] + 1])
    return None


def _lc_all_adjoint_symmetry_order_variants(
    left: tuple[int, ...],
    right: tuple[int, ...],
    *,
    left_all_adjoint: bool,
    right_all_adjoint: bool,
    result_reflection_proven: bool,
    fold_result_reflections: bool = True,
) -> tuple[tuple[tuple[int, ...], tuple[float, float]], ...]:
    """Return signed pure-adjoint LC symmetry variants."""

    n1 = len(left)
    n2 = len(right)
    switch1 = 2 if left_all_adjoint and n1 >= 2 else 1
    switch2 = 2 if right_all_adjoint and n2 >= 2 else 1
    switch3 = 2 if result_reflection_proven else 1
    variants: list[tuple[tuple[int, ...], tuple[float, float]]] = []
    for i in range(1, switch1 + 1):
        for j in range(1, switch2 + 1):
            for k in range(1, switch3 + 1):
                invert = 0
                if (i == 2 and k == 1) or (j == 2 and k == 2):
                    invert |= 1
                if (i == 2 and k == 2) or (j == 2 and k == 1):
                    invert |= 2
                if k == 1:
                    first = tuple(reversed(left)) if invert & 1 else left
                    second = tuple(reversed(right)) if invert & 2 else right
                else:
                    first = tuple(reversed(right)) if invert & 1 else right
                    second = tuple(reversed(left)) if invert & 2 else left
                proposed = (*first, *second)
                if (
                    result_reflection_proven
                    and fold_result_reflections
                    and not _lc_all_adjoint_symmetry_order_kept(proposed)
                ):
                    continue
                negative = (
                    (k == 2) ^ (j == 2 and n2 % 2 == 0) ^ (i == 2 and n1 % 2 == 0)
                )
                variants.append((proposed, (-1.0, 0.0) if negative else (1.0, 0.0)))
    return tuple(variants)


def _lc_all_adjoint_symmetry_order_kept(labels: tuple[int, ...]) -> bool:
    if not labels:
        return False
    min_label = min(labels)
    max_label = max(labels)
    return labels.index(min_label) < labels.index(max_label)


def _complex_weight_mul(
    left: tuple[float, float],
    right: tuple[float, float],
) -> tuple[float, float]:
    return (
        left[0] * right[0] - left[1] * right[1],
        left[0] * right[1] + left[1] * right[0],
    )


def _canonical_lc_ordered_labels(
    labels: Iterable[int],
    sector: LCColorSector,
) -> tuple[int, ...]:
    label_tuple = tuple(labels)
    label_set = set(label_tuple)
    for word in _sector_intermediate_order_words(sector):
        positions = _line_positions(label_tuple, word)
        if not positions:
            continue
        if not _positions_contiguous(positions):
            continue
        word_labels = set(word)
        extras = tuple(sorted(label for label in label_set if label not in word_labels))
        segment = tuple(word[positions[0] : positions[-1] + 1])
        if not _line_local_singlet_extras_allowed(segment, extras, sector):
            continue
        return (*segment, *extras)
    return tuple(sorted(label_set))


def _sector_intermediate_order_words(
    sector: LCColorSector,
    *,
    include_compatible_traversals: bool = True,
    process: CanonicalProcessIR | None = None,
) -> tuple[tuple[int, ...], ...]:
    """Return LC words used for intermediate current construction.

    A physical multi-line sector admits several block traversals.  Cyclically
    equivalent traversals describe the same closure, so normalize every word
    to the physical sector's authenticated closure sink and deduplicate it.
    These are private compatibility words, not public legacy amplitude-order
    representatives.  This retains the distinct cyclic classes needed by
    three or more open lines without creating duplicate physical sectors.

    Non-LC recursion keeps one sector-private traversal.  For open lines (also
    those beside the closed traces of a lines-and-traces sector) this is the
    authenticated canonical closure traversal, so intermediate currents and
    the final sink use the same orientation without changing the public
    physical colour word.
    """

    physical_words = sector.color_words
    if (
        sector.kind == "lines-and-traces"
        and len(sector.open_color_lines) > 1
        and process is not None
        and process.color_accuracy == "lc"
    ):
        # A leading-colour lines-and-traces sector is built on its own, with
        # no block-order aliases: one traversal of its open lines does not
        # hold every tree (three lines beside a trace lost and doubled trees).
        # Its open lines take the compatible traversals of open-line sectors;
        # the closed traces follow.
        open_lines = replace(sector, kind="open-lines", closed_traces=())
        return (
            *_sector_intermediate_order_words(
                open_lines, include_compatible_traversals=True, process=process
            ),
            *sector.closed_traces,
        )
    if not include_compatible_traversals:
        if (
            sector.kind in {"open-lines", "lines-and-traces"}
            and sector.open_color_lines
            and process is not None
        ):
            # The open lines of a lines-and-traces sector (its first word; the
            # closed traces follow) close on the same canonical traversal.
            canonical_word = sector.canonical_closure_traversal_word(process)
            return (
                (canonical_word, *physical_words[1:])
                if canonical_word
                else physical_words
            )
        return physical_words or sector.admissible_traversal_words
    if sector.kind != "open-lines" or not physical_words or not physical_words[0]:
        return physical_words or sector.admissible_traversal_words

    sink_label = (
        int(physical_words[0][-1])
        if process is None
        else sector.canonical_closure_sink_label(process)
    )
    if sink_label is None:
        return physical_words
    words: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()
    for raw_word in sector.admissible_traversal_words:
        normalized = tuple(int(label) for label in raw_word)
        if sink_label in normalized:
            sink_index = normalized.index(sink_label)
            word = (
                *normalized[sink_index + 1 :],
                *normalized[: sink_index + 1],
            )
        else:
            word = normalized
        if word in seen:
            continue
        seen.add(word)
        words.append(word)
    return tuple(words)


def _lc_word_with_sink_last(
    word: Iterable[int],
    sink_label: int | None,
) -> tuple[int, ...]:
    normalized = tuple(int(label) for label in word)
    if sink_label is None or sink_label not in normalized:
        return normalized
    sink_index = normalized.index(sink_label)
    rotated = (
        *normalized[sink_index + 1 :],
        *normalized[: sink_index + 1],
    )
    current_word = rotated[:-1]
    if current_word and not _lc_all_adjoint_symmetry_order_kept(current_word):
        current_word = tuple(reversed(current_word))
    return (*current_word, rotated[-1])


def _line_local_singlet_extras_allowed(
    colored_segment: Iterable[int],
    extras: Iterable[int],
    sector: LCColorSector,
) -> bool:
    extra_set = set(extras)
    if not extra_set:
        return True
    if sector.kind == "lines-and-traces":
        # A closed trace joins an open-line current only as a whole (through
        # the colour singlet it closed into).
        for trace in sector.closed_traces:
            if set(trace) <= extra_set:
                extra_set -= set(trace)
    if sector.kind != "open-lines":
        return extra_set.issubset(set(sector.singlet_labels))
    return extra_set.issubset(set(sector.singlet_labels))


def _labels_mask(labels: Iterable[int]) -> int:
    mask = 0
    for label in labels:
        mask |= 1 << (label - 1)
    return mask


def _mask_labels(mask: int) -> tuple[int, ...]:
    return tuple(index + 1 for index in range(mask.bit_length()) if mask & (1 << index))


def _canonical_sink_mask(process_ir: CanonicalProcessIR, model: Model) -> int:
    fermion_labels = [
        leg.label
        for leg in process_ir.legs
        if leg.outgoing_pdg is not None
        and _known_fermion_statistics(model, int(leg.outgoing_pdg)) is True
    ]
    if fermion_labels:
        return 1 << (min(fermion_labels) - 1)
    labels = [leg.label for leg in process_ir.legs if leg.outgoing_pdg is not None]
    if not labels:
        return 0
    return 1 << (min(labels) - 1)


def _gluon_sink_for_colourless_sink(
    process_ir: CanonicalProcessIR, model: Model, label: int
) -> int:
    """A colourless sink of a process whose colour is gluons alone closes no
    colour: every tree joins the gluons into a colour singlet first (a
    colourless pair turned into gluons through the singlet-gluons vertex,
    ``Z Z > g g``), which the colour engine builds as no current. Such a
    process closes at its first gluon instead; any other sink is kept."""

    representations = {
        leg.label: _known_color_representation(model, int(leg.outgoing_pdg))
        for leg in process_ir.legs
        if leg.outgoing_pdg is not None
    }
    if representations.get(label) not in (None, 1):
        return label
    coloured = [
        leg_label
        for leg_label, representation in representations.items()
        if representation not in (None, 1)
    ]
    if not coloured or any(representations[other] != 8 for other in coloured):
        return label
    return min(coloured)


def _closure_candidate_splits(
    process_ir: CanonicalProcessIR,
    model: Model,
    color_engine: ColorEngine,
    *,
    reference_color_order: tuple[int, ...] | None = None,
) -> tuple[tuple[int, int], ...]:
    full_mask = _labels_mask(leg.label for leg in process_ir.legs)
    splits: list[tuple[int, int]] = []
    split_seen: set[tuple[int, int]] = set()
    sink_labels: list[int] = []
    if color_engine.shared_lc_fixed_sink_label is not None:
        sink_labels.append(color_engine.shared_lc_fixed_sink_label)
    sectors = color_engine.color_plan.sectors
    if not sink_labels and (
        color_engine.color_plan.color_accuracy == "lc"
        or color_engine.shared_single_trace
        or any(sector.kind == "open-lines" for sector in sectors)
    ):
        if reference_color_order is not None:
            selected_sectors = tuple(
                sector
                for sector in sectors
                if reference_color_order in sector.admissible_traversal_words
            )
            if selected_sectors:
                sectors = selected_sectors
        for sector in sectors:
            # A public reference word selects a physical sector, but its
            # terminal label is not a private recursion sink.  Final closure
            # always uses that sector's authenticated canonical traversal.
            sink_label = sector.canonical_closure_sink_label(process_ir)
            if sink_label is not None:
                sink_labels.append(sink_label)
    if not sink_labels and reference_color_order:
        leg_by_label = {leg.label: leg for leg in process_ir.legs}
        colored_reference_labels: list[int] = []
        ordered_reference_labels: list[int] = []
        for raw_label in reference_color_order:
            label = int(raw_label)
            if not (full_mask & (1 << (label - 1))):
                continue
            ordered_reference_labels.append(label)
            leg = leg_by_label.get(label)
            if leg is None or leg.outgoing_pdg is None:
                continue
            representation = _known_color_representation(
                model,
                int(leg.outgoing_pdg),
            )
            if representation is not None and representation != 1:
                colored_reference_labels.append(label)
        if colored_reference_labels:
            sink_labels.append(colored_reference_labels[-1])
        elif ordered_reference_labels:
            sink_labels.append(ordered_reference_labels[-1])
    if not sink_labels:
        fallback_sink_mask = _canonical_sink_mask(process_ir, model)
        fallback_sink_labels = _mask_labels(fallback_sink_mask)
        if fallback_sink_labels:
            sink_labels.append(
                _gluon_sink_for_colourless_sink(
                    process_ir, model, fallback_sink_labels[0]
                )
            )
    seen: set[int] = set()
    for label in sink_labels:
        if label in seen:
            continue
        seen.add(label)
        sink_mask = 1 << (label - 1)
        if not (sink_mask & full_mask):
            continue
        split = (full_mask ^ sink_mask, sink_mask)
        if split in split_seen:
            continue
        split_seen.add(split)
        splits.append(split)
    return tuple(splits)


def _closure_side_reachable_masks(
    full_mask: int,
    candidate_splits: Iterable[tuple[int, int]],
) -> frozenset[int]:
    """Return current masks that can feed one configured amplitude closure.

    The generic forward sweep otherwise builds every locally valid current for
    every proper subset, then removes dead currents after closure.  AmpliCol's
    library generation is faster because it knows which endpoint side each
    current can ultimately feed.  This helper applies the same idea without
    naming a process family: once the generic closure splitter has selected the
    possible amplitude endpoint masks, any useful intermediate current must be
    a submask of one of those endpoint masks.
    """

    allowed: set[int] = set()
    for left_mask, right_mask in candidate_splits:
        for side_mask in (left_mask, right_mask):
            submask = side_mask & full_mask
            while submask:
                allowed.add(submask)
                submask = (submask - 1) & side_mask
    return frozenset(allowed)


def _lc_color_order_reachable_masks(
    process_ir: CanonicalProcessIR,
    color_plan: GenericColorPlan,
    model: Model,
) -> frozenset[int] | None:
    """Return subset masks compatible with at least one LC colour word.

    This is process-generic pruning.  It only uses model colour
    representations and the LC words produced by the colour planner.  Any
    useful coloured current in a colour-ordered recursion must cover a
    contiguous segment of one compatibility word.  Colour singlets are left as
    attachments to those segments because their allowed positions are governed
    by ordinary model vertices and the existing singlet-order rule.
    """

    if not color_plan.sectors:
        return None

    full_mask = _labels_mask(leg.label for leg in process_ir.legs)
    colored_labels: set[int] = set()
    singlet_labels: set[int] = set()
    for leg in process_ir.legs:
        if leg.outgoing_pdg is None:
            return None
        representation = _known_color_representation(model, int(leg.outgoing_pdg))
        if representation is None:
            return None
        if representation != 1:
            colored_labels.add(leg.label)
        else:
            singlet_labels.add(leg.label)

    if not colored_labels:
        return frozenset(_nonzero_submasks(full_mask))

    # Every sector is checked before any word is walked: one mismatch
    # anywhere disables the pruning.
    for sector in color_plan.sectors:
        sector_colored_labels = {
            label for group in sector.coloured_label_groups for label in group
        }
        if sector_colored_labels != colored_labels:
            return None
        if set(sector.singlet_labels) != singlet_labels:
            return None

    bits = {label: 1 << (label - 1) for label in colored_labels}
    every_mask = (1 << full_mask.bit_count()) - 1
    allowed: set[int] = set()
    walked: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
    singlet_submasks: dict[tuple[int, ...], tuple[int, ...]] = {}
    for sector in color_plan.sectors:
        if len(allowed) == every_mask:
            # Every non-empty submask is allowed already.
            break
        singlets = sector.singlet_labels
        submasks = singlet_submasks.get(singlets)
        if submasks is None:
            submasks = singlet_submasks[singlets] = _submasks_for_labels(singlets)
        # A current of colour singlets alone: on open lines a boson exchanged
        # between them, in a trace or singlet sector a singlet that a
        # colour-identity vertex joins to two gluons (the HEFT H g g with an
        # internal Higgs, g g > z z, g g > h h).
        allowed.update(submask for submask in submasks if submask)
        for raw_word in sector.admissible_traversal_words:
            word = tuple(bits[label] for label in raw_word if label in bits)
            if (word, singlets) in walked:
                continue
            walked.add((word, singlets))
            # Each segment of the word, with any subset of the singlets
            # (the empty one included), on open lines too.
            for start in range(len(word)):
                segment_mask = 0
                for bit in word[start:]:
                    segment_mask |= bit
                    for submask in submasks:
                        allowed.add(segment_mask | submask)

    for label in colored_labels:
        allowed.add(1 << (label - 1))
    for label in singlet_labels:
        allowed.add(1 << (label - 1))
    return frozenset(mask for mask in allowed if mask & full_mask)


def _submasks_for_labels(labels: Iterable[int]) -> tuple[int, ...]:
    label_tuple = tuple(labels)
    masks: list[int] = []
    count = len(label_tuple)
    for bits in range(1 << count):
        mask = 0
        for index, label in enumerate(label_tuple):
            if bits & (1 << index):
                mask |= 1 << (label - 1)
        masks.append(mask)
    return tuple(masks)


def _nonzero_submasks(mask: int) -> tuple[int, ...]:
    submasks: list[int] = []
    submask = mask
    while submask:
        submasks.append(submask)
        submask = (submask - 1) & mask
    return tuple(submasks)
