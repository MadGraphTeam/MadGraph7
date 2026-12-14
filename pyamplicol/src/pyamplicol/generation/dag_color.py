# SPDX-License-Identifier: 0BSD
"""Local color-flow state transitions for generic DAG generation."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
from functools import cached_property
from itertools import pairwise

from ..color.plan import GenericColorPlan, LCColorSector
from ..models.base import Model, Vertex
from ..models.contracts import U1_IDENTITY_SUFFIX, U1_SUBTRACTION_AUXILIARY_KIND
from ..processes.ir import ProcessLegIR
from .dag_ordering import (
    _closure_combination_matches_word,
    _known_color_representation,
    _known_fermion_statistics,
    _labels_projected_to_word,
    _lc_word_with_sink_last,
    _line_local_singlet_extras_allowed,
    _mask_labels,
    _ordered_combination_matches_word,
    _ordered_combination_segment,
    _sector_group_indices_for_label,
    _sector_intermediate_order_words,
    _word_contains_ordered_segment,
)
from .dag_types import (
    _LC_FIERZ_SINGLET_BASIS,
    ColorFlow,
    ColorState,
    CurrentIndex,
    _lc_color_identity_closure_key,
    _lc_color_identity_closures,
    _lc_color_identity_closures_compatible,
)

_LC_SECTOR_SUPPORT_PREFIX = "lc-sector-support:"
# Auxiliary kinds of contact vertices: ``ufo-contact:`` and
# ``ufo-contact-tree:`` (``models/compiler_entry.py``,
# ``models/compiler_contact_trees.py``). A four-point vertex is a partial
# merge into one auxiliary and a final merge out of it; larger colour-singlet
# contacts merge auxiliaries with each other.
_CONTACT_AUXILIARY_PREFIX = "ufo-contact"
# Basis key of a colour-singlet contact auxiliary built from two inputs that
# carry complete quark lines: the line groups of its left input, so that the
# final merge sees all four legs of the vertex.
_SINGLET_CONTACT_PARTIAL_PREFIX = "singlet-contact-partial:"
# Basis key of the complete open lines that a colour singlet closed into a
# cycle of their own (``ColorEngine._singlet_cycle_labels``): like a closed
# trace, they no longer take a place in the open-line word.
_CLOSED_LINES_PREFIX = "lc-closed-lines:"


# Basis key of a current built through a traversal word that the request
# would not use without singlet cycles (``ColorEngine._sector_words``): such a
# current enters only a tree that a colour singlet closes into a cycle.
_CYCLE_TRAVERSAL_KEY = "lc-cycle-traversal"


def _closed_lines_key(labels: Iterable[int]) -> str:
    return _CLOSED_LINES_PREFIX + ",".join(str(label) for label in sorted(labels))


def _closed_line_labels(basis_keys: Iterable[str]) -> frozenset[int]:
    return frozenset(
        int(label)
        for key in basis_keys
        if key.startswith(_CLOSED_LINES_PREFIX)
        for label in key.removeprefix(_CLOSED_LINES_PREFIX).split(",")
        if label
    )


def _lc_sector_support_key(sector_ids: Iterable[int]) -> str:
    normalized = sorted(set(int(value) for value in sector_ids))
    return _LC_SECTOR_SUPPORT_PREFIX + ",".join(str(value) for value in normalized)


def _lc_sector_support(basis_keys: Iterable[str]) -> frozenset[int] | None:
    supports: list[frozenset[int]] = []
    for key in basis_keys:
        if not key.startswith(_LC_SECTOR_SUPPORT_PREFIX):
            continue
        payload = key.removeprefix(_LC_SECTOR_SUPPORT_PREFIX)
        try:
            support = frozenset(int(value) for value in payload.split(",") if value)
        except ValueError:
            return frozenset()
        if not support:
            return frozenset()
        supports.append(support)
    if not supports:
        return None
    result = set(supports[0])
    for support in supports[1:]:
        result.intersection_update(support)
    return frozenset(result)


def _without_lc_sector_support(basis_keys: Iterable[str]) -> set[str]:
    return {key for key in basis_keys if not key.startswith(_LC_SECTOR_SUPPORT_PREFIX)}


# Open colour-flow ends (incoming, outgoing) of a block by the colour
# representation of its current: an adjoint current has both, a fundamental one
# only the outgoing end, an antifundamental one only the incoming end.
_LOOP_BLOCK_OPEN_ENDS = {
    1: (False, False),
    3: (False, True),
    -3: (True, False),
    8: (True, True),
}


def loop_block_word_open_ends(
    word: Iterable[int],
    *,
    fundamental: frozenset[int],
    antifundamental: frozenset[int],
) -> tuple[bool, bool] | None:
    """Return the open colour-flow ends of a block word, or ``None``.

    A block word lists the coloured legs of a tree current along its U(N)
    colour-flow strings. A string runs from a fundamental leg (or the incoming
    open end) through adjoint legs to an antifundamental leg (or the outgoing
    open end); consecutive strings are concatenated, so an antifundamental leg
    is followed by a fundamental one exactly at a string boundary. Only the
    first string may start open and only the last may end open; inner strings
    are closed lines. Unlike Born segments, block words are not restricted to
    the Born colour words: a loop line closes the open ends.
    """

    labels = tuple(word)
    for left, right in pairwise(labels):
        if (left in antifundamental) != (right in fundamental):
            return None
    if not labels:
        return (False, False)
    return (labels[0] not in fundamental, labels[-1] not in antifundamental)


def _cyclically_increasing(first: int, second: int, third: int) -> bool:
    return first < second < third or second < third < first or third < first < second


def _singlet_contact_partial_key(left_groups: Iterable[int]) -> str:
    return _SINGLET_CONTACT_PARTIAL_PREFIX + ",".join(
        str(group) for group in sorted(left_groups)
    )


def _singlet_contact_partial_groups(basis_keys: Iterable[str]) -> frozenset[int] | None:
    for key in basis_keys:
        if key.startswith(_SINGLET_CONTACT_PARTIAL_PREFIX):
            payload = key.removeprefix(_SINGLET_CONTACT_PARTIAL_PREFIX)
            return frozenset(int(group) for group in payload.split(","))
    return None


def _is_fundamental_colored_fermion(model: Model, particle_id: int) -> bool:
    representation = _known_color_representation(model, particle_id)
    return (
        representation is not None
        and abs(representation) == 3
        and _known_fermion_statistics(model, particle_id) is True
    )


def _is_fundamental_line_auxiliary(model: Model, particle_id: int) -> bool:
    try:
        auxiliary_kind = model.auxiliary_kind(particle_id)
    except (KeyError, NotImplementedError, TypeError, ValueError):
        return False
    return auxiliary_kind == U1_SUBTRACTION_AUXILIARY_KIND


def _fundamental_line_auxiliary_ids(model: Model) -> frozenset[int]:
    """Identify proven unphysical singlet currents attached to fundamental lines."""

    auxiliary_ids: set[int] = set()
    for vertex in model.vertices:
        for index, particle_id in enumerate(vertex.particles):
            if not _is_fundamental_line_auxiliary(model, particle_id):
                continue
            other_particles = vertex.particles[:index] + vertex.particles[index + 1 :]
            if all(
                _is_fundamental_colored_fermion(model, other_particle)
                for other_particle in other_particles
            ):
                auxiliary_ids.add(particle_id)
    return frozenset(auxiliary_ids)


def _singlet_contact_auxiliary_ids(
    model: Model,
) -> tuple[frozenset[int], frozenset[int]]:
    """Colour-singlet contact auxiliaries of four-point vertices, and those
    of larger contacts, which share a model vertex with another one."""

    auxiliary_ids: set[int] = set()
    for vertex in model.vertices:
        for particle_id in vertex.particles:
            try:
                auxiliary_kind = model.auxiliary_kind(particle_id)
            except (KeyError, NotImplementedError, TypeError, ValueError):
                continue
            if (
                auxiliary_kind is not None
                and auxiliary_kind.startswith(_CONTACT_AUXILIARY_PREFIX)
                and _known_color_representation(model, particle_id) == 1
            ):
                auxiliary_ids.add(particle_id)
    nested = {
        particle_id
        for vertex in model.vertices
        if sum(particle in auxiliary_ids for particle in vertex.particles) > 1
        for particle_id in vertex.particles
        if particle_id in auxiliary_ids
    }
    return frozenset(auxiliary_ids - nested), frozenset(nested)


def color_model_auxiliaries(
    model: Model,
) -> tuple[frozenset[int], frozenset[int], frozenset[int]]:
    """The fundamental-line, singlet-contact and nested singlet-contact
    auxiliary ids a ``ColorEngine`` uses: they read the model alone."""

    return (
        _fundamental_line_auxiliary_ids(model),
        *_singlet_contact_auxiliary_ids(model),
    )


class ColorEngine:
    """Local colour-flow engine used by the process-generic recursion."""

    def __init__(
        self,
        color_plan: GenericColorPlan,
        model: Model,
        *,
        shared_lc_all_ordering_symmetry: bool = False,
        cache_shared_lc_orderings: bool = False,
        loop_blocks: bool = False,
        singlet_cycles: bool = False,
        model_auxiliaries: tuple[frozenset[int], frozenset[int], frozenset[int]]
        | None = None,
    ) -> None:
        """``loop_blocks`` selects loop-request block currents.
        ``model_auxiliaries``: ``color_model_auxiliaries(model)``, when shared.

        Loop blocks are sector-independent U(N) colour-flow currents: their
        words are every valid string concatenation over the leg subset
        (``loop_block_word_open_ends``), not only segments of Born words, and
        the U(1)-subtraction auxiliary is admitted for any number of external
        quark lines because loop lines can absorb it. No reflection folding
        or Born-sector bookkeeping applies.

        ``singlet_cycles``: the request has trees in which a colour singlet
        joins quark lines through a vertex with gluons alone (the HEFT
        ``H g g`` fed by quark-pair gluons, ``d~ d > t~ t g``). The singlet
        closes a cycle of complete lines of its own, whose adjoint strings are
        no segments of the sector words (``_singlet_cycle_arc_labels``) and
        whose lines then take no place in the word
        (``_singlet_cycle_labels``). Such requests are built per sector, at
        leading colour too.
        """

        self.color_plan = color_plan
        self.model = model
        self._loop_blocks = bool(loop_blocks)
        self._singlet_cycles = bool(singlet_cycles) and not self._loop_blocks
        self._singlet_cycle_vertex_cache: dict[Vertex, bool] = {}
        self._alias_owner_cache: dict[int, bool] = {}
        self._sector_words_cache: dict[
            int, tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]]
        ] = {}
        self._sector_by_id = {sector.id: sector for sector in color_plan.sectors}
        self._line_trace_plan = any(
            sector.kind == "lines-and-traces" for sector in color_plan.sectors
        )
        self._leg_by_label = {leg.label: leg for leg in color_plan.process.legs}
        self._color_rep_by_label: dict[int, int | None] = {}
        for label, leg in self._leg_by_label.items():
            if leg.outgoing_pdg is None:
                self._color_rep_by_label[label] = None
                continue
            self._color_rep_by_label[label] = _known_color_representation(
                self.model,
                leg.outgoing_pdg,
            )
        self._label_is_color_singlet = {
            label: representation == 1
            for label, representation in self._color_rep_by_label.items()
        }
        self._shared_lc_coloured_labels = {
            label
            for label, representation in self._color_rep_by_label.items()
            if representation is not None and representation != 1
        }
        self._shared_lc_singlet_labels = {
            label
            for label, representation in self._color_rep_by_label.items()
            if representation == 1
        }
        # The open colour-line ends: a fundamental label starts a line, an
        # antifundamental one ends it (all-outgoing conventions).
        self._line_start_labels = frozenset(
            label
            for label, representation in self._color_rep_by_label.items()
            if representation == 3
        )
        self._line_end_labels = frozenset(
            label
            for label, representation in self._color_rep_by_label.items()
            if representation == -3
        )
        (
            self._fundamental_line_auxiliary_ids,
            self._singlet_contact_auxiliary_ids,
            self._nested_singlet_contact_auxiliary_ids,
        ) = (
            color_model_auxiliaries(model)
            if model_auxiliaries is None
            else model_auxiliaries
        )
        self._distinguished_line_by_sector: dict[int, int | None] = {}
        self._fundamental_fermion_pair_count = (
            self._external_fundamental_fermion_pair_count()
        )
        self._vertex_has_colour_cache: dict[tuple[int, int, int, int], bool] = {}
        self._absorbing_sides_cache: dict[Vertex, tuple[bool, bool] | None] = {}
        self._ordered_combination_labels_cache: dict[
            tuple[int, tuple[int, ...], tuple[int, ...], int, int, int, int],
            tuple[int, ...] | None,
        ] = {}
        self._shared_lc_proposed_labels_cache: (
            dict[tuple[tuple[int, ...], bool], tuple[int, ...] | None] | None
        ) = {} if cache_shared_lc_orderings else None
        # ``_shared_single_trace`` and ``_shared_lc_orderings`` are evaluated
        # on first use (``_init_loop_blocks`` sets both).
        if self._loop_blocks:
            self._init_loop_blocks(shared_lc_all_ordering_symmetry)
        self._shared_lc_all_ordering_symmetry = bool(
            shared_lc_all_ordering_symmetry
            and self._shared_lc_orderings
            and not color_plan.truncated
        )
        all_adjoint_process_symmetry = bool(
            self._shared_lc_all_ordering_symmetry
            and self._external_massless_adjoint_vectors
        )
        self._shared_lc_fixed_sink_label = (
            max(self._shared_lc_coloured_labels)
            if all_adjoint_process_symmetry and self._shared_lc_coloured_labels
            else None
        )

    @cached_property
    def _color_plan_matches_model(self) -> bool:
        return self._color_plan_matches_model_roles()

    @cached_property
    def _external_massless_adjoint_vectors(self) -> bool:
        return self._all_external_massless_adjoint_vectors()

    @cached_property
    def _shared_single_trace(self) -> bool:
        color_plan = self.color_plan
        if not (
            color_plan.color_accuracy in {"nlc", "full"}
            and bool(color_plan.sectors)
            and all(sector.kind == "single-trace" for sector in color_plan.sectors)
            and self._color_plan_matches_model
            and self._external_massless_adjoint_vectors
        ):
            return False
        try:
            return bool(
                self.model.shared_single_trace_color_basis_is_proven(color_plan.process)
            )
        except (KeyError, NotImplementedError, TypeError, ValueError):
            return False

    @cached_property
    def _shared_lc_orderings(self) -> bool:
        color_plan = self.color_plan
        return (
            (
                color_plan.color_accuracy == "lc"
                or (
                    color_plan.color_accuracy in {"nlc", "full"}
                    and self._fundamental_fermion_pair_count == 1
                )
            )
            and bool(color_plan.sectors)
            and bool(self._shared_lc_coloured_labels)
            # Closed gluon traces beside open lines, and lines that a colour
            # singlet closes into a cycle, are built per sector.
            and not any(
                sector.kind == "lines-and-traces" for sector in color_plan.sectors
            )
            and not self._singlet_cycles
            and self._color_plan_matches_model
        )

    # The word tables below read only the plan and the flags above; they
    # are built on first use (the closure-order sweep reads none of them).
    @cached_property
    def _shared_single_trace_words(self) -> tuple[tuple[int, ...], ...]:
        return tuple(
            word
            for sector in self.color_plan.sectors
            for word in (sector.color_words or ())
        )

    @cached_property
    def _shared_single_trace_word_set(self) -> frozenset[tuple[int, ...]]:
        return frozenset(self._shared_single_trace_words)

    @cached_property
    def _shared_single_trace_segments(self) -> frozenset[tuple[int, ...]]:
        return frozenset(
            tuple(word[start:stop])
            for word in self._shared_single_trace_words
            for start in range(len(word))
            for stop in range(start + 1, len(word) + 1)
        )

    @cached_property
    def _shared_single_trace_closure_sector_ids_by_word(
        self,
    ) -> dict[tuple[int, ...], tuple[int, ...]]:
        closure_sector_ids_by_word: dict[tuple[int, ...], set[int]] = {}
        for sector in self.color_plan.sectors:
            for word in sector.admissible_traversal_words:
                closure_sector_ids_by_word.setdefault(tuple(word), set()).add(
                    int(sector.id)
                )
        return {
            word: tuple(sorted(sector_ids))
            for word, sector_ids in closure_sector_ids_by_word.items()
        }

    @cached_property
    def _shared_lc_words_by_sector(
        self,
    ) -> tuple[tuple[LCColorSector, tuple[tuple[int, ...], ...]], ...]:
        return tuple(
            (
                sector,
                tuple(
                    _lc_word_with_sink_last(
                        word,
                        self._shared_lc_fixed_sink_label,
                    )
                    for word in _sector_intermediate_order_words(
                        sector,
                        include_compatible_traversals=self._shared_lc_orderings,
                        process=self.color_plan.process,
                    )
                ),
            )
            for sector in self.color_plan.sectors
        )

    @cached_property
    def _shared_lc_word_tables(
        self,
    ) -> tuple[
        dict[tuple[int, ...], tuple[int, ...]],
        dict[tuple[int, ...], tuple[int, ...]],
        frozenset[tuple[int, ...]],
    ]:
        if not (self._shared_lc_orderings and not self._loop_blocks):
            return {}, {}, frozenset()
        sector_ids_by_word: dict[tuple[int, ...], list[int]] = {}
        sector_ids_by_segment: dict[tuple[int, ...], set[int]] = {}
        segments: set[tuple[int, ...]] = set()
        for sector in self.color_plan.sectors:
            for word in _sector_intermediate_order_words(
                sector,
                process=self.color_plan.process,
            ):
                normalized_word = _lc_word_with_sink_last(
                    word,
                    self._shared_lc_fixed_sink_label,
                )
                sector_ids_by_word.setdefault(normalized_word, []).append(
                    int(sector.id)
                )
            for word in _sector_intermediate_order_words(
                sector,
                process=self.color_plan.process,
            ):
                normalized_word = _lc_word_with_sink_last(
                    word,
                    self._shared_lc_fixed_sink_label,
                )
                for start in range(len(normalized_word)):
                    for stop in range(start + 1, len(normalized_word) + 1):
                        segment = tuple(normalized_word[start:stop])
                        segments.add(segment)
                        sector_ids_by_segment.setdefault(segment, set()).add(
                            int(sector.id)
                        )
        return (
            {word: tuple(ids) for word, ids in sector_ids_by_word.items()},
            {
                segment: tuple(sorted(ids))
                for segment, ids in sector_ids_by_segment.items()
            },
            frozenset(segments),
        )

    @property
    def _shared_lc_sector_ids_by_word(self) -> dict[tuple[int, ...], tuple[int, ...]]:
        return self._shared_lc_word_tables[0]

    @property
    def _shared_lc_sector_ids_by_segment(
        self,
    ) -> dict[tuple[int, ...], tuple[int, ...]]:
        return self._shared_lc_word_tables[1]

    @property
    def _shared_lc_segments(self) -> frozenset[tuple[int, ...]]:
        return self._shared_lc_word_tables[2]

    def _init_loop_blocks(self, shared_lc_all_ordering_symmetry: bool) -> None:
        if shared_lc_all_ordering_symmetry:
            raise ValueError("loop-request blocks are never reflection folded")
        unsupported = sorted(
            label
            for label, representation in self._color_rep_by_label.items()
            if representation not in _LOOP_BLOCK_OPEN_ENDS
        )
        if unsupported:
            raise ValueError(
                "loop-request blocks need singlet, (anti)fundamental or adjoint "
                f"external colour; legs {unsupported} are not colour-flow lowerable"
            )
        self._loop_fundamental_labels = frozenset(
            label
            for label, representation in self._color_rep_by_label.items()
            if representation == 3
        )
        self._loop_antifundamental_labels = frozenset(
            label
            for label, representation in self._color_rep_by_label.items()
            if representation == -3
        )
        self._loop_adjoint_labels = frozenset(
            label
            for label, representation in self._color_rep_by_label.items()
            if representation == 8
        )
        self._shared_single_trace = False
        self._shared_lc_orderings = bool(self._shared_lc_coloured_labels)

    def _loop_block_word_open_ends(
        self,
        coloured_labels: tuple[int, ...],
    ) -> tuple[bool, bool] | None:
        return loop_block_word_open_ends(
            coloured_labels,
            fundamental=self._loop_fundamental_labels,
            antifundamental=self._loop_antifundamental_labels,
        )

    def _loop_block_flows(
        self,
        left: ColorState,
        right: ColorState,
        vertex: Vertex,
        ordered_external_labels: tuple[int, ...],
    ) -> tuple[ColorFlow, ...]:
        groups = self._lc_combined_line_groups(left, right, vertex)
        if groups is None:
            return ()
        result = vertex.particles[2]
        representation = (
            1
            if result in self._fundamental_line_auxiliary_ids
            else _known_color_representation(self.model, result)
        )
        coloured = tuple(
            label
            for label in ordered_external_labels
            if label in self._shared_lc_coloured_labels
        )
        traces = tuple(sorted({*left.traces, *right.traces}))
        lines = tuple(sorted({*left.lines, *right.lines}))
        absorbing = self._loop_block_absorbing_sides(vertex)
        if absorbing is not None:
            # A colour-singlet input of an adjoint merge or of a closing (a
            # U(1)-subtraction auxiliary, a boson of a quark pair, an
            # identity contact line) keeps its complete strings as closed
            # lines; the word is that of the coloured input.
            split = self._loop_block_split_singlet_strings(coloured, absorbing)
            if split is None:
                return ()
            strings, coloured = split
            lines = tuple(sorted({*lines, *strings}))
            if not coloured:
                # The identity alone: projected out (an adjoint output) or
                # never generated (a closing, ``synthesize_u1_projections``).
                return ()
            if (
                representation == 1
                and not set(coloured) & self._loop_fundamental_labels
                and self._is_physical_adjoint(vertex.particles[absorbing.index(False)])
            ):
                # The trace of one gluon current vanishes unless it holds a
                # quark line (structure constants and SU(N) external legs).
                return ()
        open_ends = self._loop_block_word_open_ends(coloured)
        closing = (
            open_ends == (True, True)
            and representation == 1
            and (
                absorbing is not None
                or all(
                    _known_color_representation(self.model, pdg) == 8
                    for pdg in vertex.particles[:2]
                )
            )
        )
        if closing:
            # A colour-identity vertex closing two adjoint currents into a
            # colour singlet: the joined word becomes a closed trace (the
            # multi-trace state of counterterm currents, design §6.1). Both
            # input orders give the same trace; one is kept
            # (``_loop_block_trace_orientation_allowed``).
            starts = [
                index
                for index, label in enumerate(coloured)
                if label in self._loop_fundamental_labels
            ]
            if not starts:
                # A word a_1 .. a_k is the generator product tau^a_k .. tau^a_1
                # (``loops.v2.blocks``), so the closed trace tr(M_left M_right)
                # reads the joined word backwards; a trace (t_1 .. t_n) is
                # tr(tau^t_1 .. tau^t_n). Traces of two labels are the same
                # either way; from three labels on the orientation counts.
                word = coloured[::-1]
                start = word.index(min(word))
                traces = tuple(sorted({*traces, word[start:] + word[:start]}))
            else:
                # Joining the open ends merges the last string (from its
                # fundamental leg to the open end) with the first: the word,
                # rotated to that leg, is a sequence of closed lines.
                rotated = coloured[starts[-1] :] + coloured[: starts[-1]]
                closed: list[tuple[int, ...]] = []
                for label in rotated:
                    if label in self._loop_fundamental_labels:
                        closed.append(())
                    closed[-1] = (*closed[-1], label)
                lines = tuple(sorted({*lines, *closed}))
        elif open_ends is None or open_ends != _LOOP_BLOCK_OPEN_ENDS.get(
            representation  # type: ignore[arg-type]
        ):
            return ()
        return (
            ColorFlow(
                state=ColorState(
                    accuracy=left.accuracy,
                    sector_id=0,
                    line_groups=groups,
                    traces=traces,
                    lines=lines,
                )
            ),
        )

    def _loop_representation(self, pdg: int) -> int | None:
        if pdg in self._fundamental_line_auxiliary_ids:
            return 1
        return _known_color_representation(self.model, pdg)

    def _loop_block_absorbing_sides(self, vertex: Vertex) -> tuple[bool, bool] | None:
        """Which input of a loop-block merge is a colour singlet whose complete
        strings become closed lines, or ``None``.

        That is a merge of one colour-singlet and one adjoint input into an
        adjoint current or a colour singlet (a closing): the word grammar
        has no place for complete strings in an open adjoint word. Merges
        into coloured fermions keep complete strings as inner strings of
        their word, and merges of two colour singlets concatenate them.
        """

        cached = self._absorbing_sides_cache.get(vertex)
        if cached is not None or vertex in self._absorbing_sides_cache:
            return cached
        left, right, result = (
            self._loop_representation(pdg) for pdg in vertex.particles
        )
        sides: tuple[bool, bool] | None = None
        if {left, right} == {1, 8} and result in (1, 8):
            sides = (left == 1, right == 1)
        self._absorbing_sides_cache[vertex] = sides
        return sides

    def _loop_block_split_singlet_strings(
        self, coloured: tuple[int, ...], sides: tuple[bool, bool]
    ) -> tuple[tuple[tuple[int, ...], ...], tuple[int, ...]] | None:
        """Split a merged word into the singlet input's complete strings and
        the adjoint input's word (``_loop_block_absorbing_sides``).

        The singlet's word is a sequence of complete strings and the
        adjoint word starts and ends open, so the split is unique: complete
        strings are read from the front (singlet on the left) or the back.
        """

        fundamental = self._loop_fundamental_labels
        antifundamental = self._loop_antifundamental_labels
        word = list(coloured)
        strings: list[tuple[int, ...]] = []
        if sides[0]:
            start = 0
            while start < len(word) and word[start] in fundamental:
                stop = start
                while word[stop] not in antifundamental:
                    stop += 1
                    if stop == len(word):
                        return None
                strings.append(tuple(word[start : stop + 1]))
                start = stop + 1
            word = word[start:]
        else:
            stop = len(word)
            while stop > 0 and word[stop - 1] in antifundamental:
                start = stop - 1
                while word[start] not in fundamental:
                    start -= 1
                    if start < 0:
                        return None
                strings.append(tuple(word[start:stop]))
                stop = start
            word = word[:stop]
        return tuple(strings), tuple(word)

    def _is_physical_adjoint(self, pdg: int) -> bool:
        """An adjoint field (not a contact line of a vertex decomposition)."""

        try:
            auxiliary_kind = self.model.auxiliary_kind(pdg)
        except (KeyError, NotImplementedError, TypeError, ValueError):
            return False
        return auxiliary_kind is None and self._loop_representation(pdg) == 8

    def _is_u1_projection_singlet(self, pdg: int) -> bool:
        """The U(1)-subtraction auxiliary or an identity contact line
        (``models.compiler_color_flow.synthesize_u1_projections``): both
        input orders of their merges are distinct colour-flow terms."""

        if pdg in self._fundamental_line_auxiliary_ids:
            return True
        try:
            auxiliary_kind = self.model.auxiliary_kind(pdg)
        except (KeyError, NotImplementedError, TypeError, ValueError):
            return False
        return auxiliary_kind is not None and auxiliary_kind.endswith(
            U1_IDENTITY_SUFFIX
        )

    def _color_plan_matches_model_roles(self) -> bool:
        if any(
            representation is None
            for representation in self._color_rep_by_label.values()
        ):
            return False
        for sector in self.color_plan.sectors:
            sector_coloured_labels = {
                label for group in sector.coloured_label_groups for label in group
            }
            if sector_coloured_labels != self._shared_lc_coloured_labels:
                return False
            if set(sector.singlet_labels) != self._shared_lc_singlet_labels:
                return False
        return True

    def _all_external_massless_adjoint_vectors(self) -> bool:
        if not self._leg_by_label:
            return False
        for leg in self._leg_by_label.values():
            if leg.outgoing_pdg is None:
                return False
            try:
                if not self.model.is_massless_adjoint_vector(leg.outgoing_pdg):
                    return False
            except (KeyError, NotImplementedError, TypeError, ValueError):
                return False
        return True

    def _is_fundamental_colored_fermion(self, particle_id: int) -> bool:
        return _is_fundamental_colored_fermion(self.model, particle_id)

    def _external_fundamental_fermion_pair_count(self) -> int:
        fundamental_count = 0
        antifundamental_count = 0
        for leg in self._leg_by_label.values():
            if leg.outgoing_pdg is None or not self._is_fundamental_colored_fermion(
                leg.outgoing_pdg
            ):
                continue
            representation = _known_color_representation(
                self.model,
                leg.outgoing_pdg,
            )
            if representation == 3:
                fundamental_count += 1
            elif representation == -3:
                antifundamental_count += 1
        return min(fundamental_count, antifundamental_count)

    def source_states_for_leg(self, leg: ProcessLegIR) -> tuple[ColorState, ...]:
        if self._shared_lc_orderings:
            leg_is_singlet = self._label_is_color_singlet.get(leg.label, False)
            return (
                ColorState(
                    accuracy=self.color_plan.color_accuracy,
                    sector_id=0,
                    line_groups=() if leg_is_singlet else (0,),
                ),
            )
        if self._shared_single_trace:
            return (
                ColorState(
                    accuracy=self.color_plan.color_accuracy,
                    sector_id=0,
                    line_groups=(0,),
                ),
            )
        if not self.color_plan.sectors:
            return (ColorState(accuracy=self.color_plan.color_accuracy),)
        states = []
        leg_is_singlet = self._label_is_color_singlet.get(leg.label, False)
        for sector in self.color_plan.sectors:
            groups = (
                ()
                if leg_is_singlet
                else _sector_group_indices_for_label(sector, leg.label)
            )
            if groups or leg_is_singlet or not sector.line_label_groups:
                states.append(
                    ColorState(
                        accuracy=self.color_plan.color_accuracy,
                        sector_id=sector.id,
                        line_groups=groups,
                    )
                )
        return tuple(states)

    def combine(
        self,
        left: ColorState,
        right: ColorState,
        vertex: Vertex,
        *,
        ordered_external_labels: tuple[int, ...] = (),
        sector_support_label_variants: tuple[tuple[int, ...], ...] | None = None,
    ) -> tuple[ColorFlow, ...]:
        if left.accuracy != right.accuracy:
            return ()
        if self._loop_blocks:
            return self._loop_block_flows(
                left,
                right,
                vertex,
                ordered_external_labels,
            )
        if not self.color_plan.sectors:
            return (
                ColorFlow(
                    state=ColorState(
                        accuracy=left.accuracy,
                        basis_key=tuple(
                            sorted(set(left.basis_key) | set(right.basis_key))
                        ),
                    )
                ),
            )
        if self._shared_single_trace:
            groups = tuple(sorted(set(left.line_groups) | set(right.line_groups)))
            return (
                ColorFlow(
                    state=ColorState(
                        accuracy=left.accuracy,
                        sector_id=0,
                        line_groups=groups or (0,),
                    )
                ),
            )
        if self._shared_lc_orderings:
            groups = self._lc_combined_line_groups(left, right, vertex)
            if groups is None:
                return ()
            projections = self._lc_projected_basis_and_weights(
                left,
                right,
                vertex,
                ordered_external_labels,
                sector_support_label_variants=sector_support_label_variants,
            )
            if not projections:
                return ()
            return tuple(
                ColorFlow(
                    state=ColorState(
                        accuracy=left.accuracy,
                        sector_id=0,
                        line_groups=groups,
                        basis_key=basis_key,
                    ),
                    weight=weight,
                )
                for basis_key, weight in projections
            )
        if left.sector_id != right.sector_id:
            return ()
        if self._line_trace_plan and not self._line_trace_singlet_allowed(
            left, right, vertex, ordered_external_labels
        ):
            return ()
        self._require_four_point_singlet_contact(left, right, vertex)
        partial_key = self._singlet_contact_partial(left, right, vertex)
        final = partial_key is None and (
            _singlet_contact_partial_groups(left.basis_key) is not None
            or _singlet_contact_partial_groups(right.basis_key) is not None
        )
        groups = self._lc_combined_line_groups(
            left,
            right,
            vertex,
            closed_groups=self._closed_line_groups(
                left.sector_id, ordered_external_labels
            ),
            sector_id=left.sector_id,
            singlet_orientation=partial_key is None and not final,
        )
        if groups is None:
            return ()
        if final and not self._singlet_contact_orientation_allowed(left, right, vertex):
            return ()
        projections = self._lc_projected_basis_and_weights(
            left,
            right,
            vertex,
            ordered_external_labels,
            sector_support_label_variants=sector_support_label_variants,
        )
        if not projections:
            return ()
        closed_lines = self._singlet_cycle_closed_lines(
            left.sector_id, vertex, ordered_external_labels, right
        )
        if closed_lines:
            projections = tuple(
                (tuple(sorted({*basis_key, _closed_lines_key(closed_lines)})), weight)
                for basis_key, weight in projections
            )
        if self._singlet_cycles and self._cycle_traversal(
            left.sector_id,
            ordered_external_labels,
            _closed_line_labels(
                (*left.basis_key, *right.basis_key, *projections[0][0])
            ),
        ):
            projections = tuple(
                (tuple(sorted({*basis_key, _CYCLE_TRAVERSAL_KEY})), weight)
                for basis_key, weight in projections
            )
        return tuple(
            ColorFlow(
                state=ColorState(
                    accuracy=left.accuracy,
                    sector_id=left.sector_id,
                    line_groups=groups,
                    basis_key=(
                        tuple(sorted((*basis_key, partial_key)))
                        if partial_key is not None
                        else tuple(
                            key
                            for key in basis_key
                            if not key.startswith(_SINGLET_CONTACT_PARTIAL_PREFIX)
                        )
                        if final
                        else basis_key
                    ),
                ),
                weight=weight,
            )
            for basis_key, weight in projections
        )

    def _singlet_passing_vertex(self, vertex: Vertex) -> int | None:
        """The input slot of the colour singlet of a colour-identity vertex
        that an adjoint current passes (the HEFT ``g H -> g``; the identity
        first merge of its contact trees), or ``None``."""

        reps = tuple(
            _known_color_representation(self.model, pdg) for pdg in vertex.particles
        )
        if (
            reps[2] not in (8, -8)
            or self.model.vertex_color_structure(vertex) != "color-identity"
        ):
            return None
        if reps[0] in (8, -8) and reps[1] == 1:
            return 1
        if reps[1] in (8, -8) and reps[0] == 1:
            return 0
        return None

    def _passed_singlet_lines(
        self,
        sector: LCColorSector,
        left_index: CurrentIndex,
        right_index: CurrentIndex,
        vertex: Vertex,
    ) -> frozenset[int] | None:
        """The open-line labels a colour singlet brings into an adjoint
        current it is passed by (``g H* -> g`` with the Higgs of a top line):
        complete lines that, like a closed cycle, take no place in the word
        from then on. The singlet joins on the right only (one input order);
        ``None`` refuses the other order."""

        slot = self._singlet_passing_vertex(vertex)
        if slot is None:
            return frozenset()
        singlet = (left_index, right_index)[slot]
        line_labels = {
            label for line in sector.open_color_lines for label in line.coloured_labels
        }
        carried = frozenset(
            label for label in singlet.ordered_external_labels if label in line_labels
        ) - _closed_line_labels(singlet.color_state.basis_key)
        if not carried:
            return frozenset()
        if slot == 0:
            return None
        return carried

    def _sector_words(
        self, sector: LCColorSector
    ) -> tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]]:
        """The words a sector builds its currents on: the words it takes
        without singlet cycles, and, for a request with singlet cycles, the
        further compatible traversals of its open lines (sink last, the
        closed traces after them) that such a tree may need.

        Invariant: a tree without a singlet cycle is built on the first words
        and closed exactly as without singlet cycles, at every accuracy
        (``_CYCLE_TRAVERSAL_KEY``, ``_cycle_closure_allowed``)."""

        cached = self._sector_words_cache.get(int(sector.id))
        if cached is not None:
            return cached
        process = self.color_plan.process
        # Without singlet cycles a leading-colour open-line plan takes the
        # shared orderings, whose words are the compatible traversals.
        shared = self.color_plan.color_accuracy == "lc" and sector.kind == "open-lines"
        base = _sector_intermediate_order_words(
            sector, include_compatible_traversals=shared, process=process
        )
        extra: tuple[tuple[int, ...], ...] = ()
        if self._singlet_cycles and sector.open_color_lines:
            lines = replace(sector, kind="open-lines", closed_traces=())
            traversals = _sector_intermediate_order_words(
                lines, include_compatible_traversals=True, process=process
            )
            extra = tuple(word for word in traversals if word not in base)
        cached = (tuple(base), extra)
        self._sector_words_cache[int(sector.id)] = cached
        return cached

    def _cycle_traversal(
        self,
        sector_id: int,
        ordered_external_labels: tuple[int, ...],
        closed: frozenset[int],
    ) -> bool:
        """Whether a merge result's open-line string is a segment of none of
        the words the sector takes without singlet cycles (it was built on a
        further traversal, ``_sector_words``)."""

        sector = self._sector_by_id.get(sector_id)
        if sector is None or not sector.open_color_lines:
            return False
        line_labels = {
            label for line in sector.open_color_lines for label in line.coloured_labels
        }
        string = tuple(
            label
            for label in ordered_external_labels
            if label in line_labels and label not in closed
        )
        if not string:
            return False
        base, _extra = self._sector_words(sector)
        return not any(
            _word_contains_ordered_segment(
                tuple(label for label in word if label not in closed), string
            )
            for word in base
        )

    def _cycle_closure_allowed(
        self,
        sector: LCColorSector,
        left_index: CurrentIndex,
        right_index: CurrentIndex,
    ) -> bool:
        """The closure of a request with singlet cycles. A tree with closed
        lines (a singlet cycle) closes in the first sector of those that
        permute the same open lines, where every traversal builds it; a tree
        without one closes as without singlet cycles: in every such sector,
        on currents of the words it takes without them."""

        keys = (*left_index.color_state.basis_key, *right_index.color_state.basis_key)
        if _closed_line_labels(keys):
            return self._alias_owner(sector)
        return _CYCLE_TRAVERSAL_KEY not in keys

    def _alias_owner(self, sector: LCColorSector) -> bool:
        """Whether the sector is the first of those that permute the same open
        lines beside the same closed traces (one colour tensor)."""

        cached = self._alias_owner_cache.get(int(sector.id))
        if cached is not None:
            return cached

        def key(candidate: LCColorSector) -> tuple[object, ...]:
            return (
                candidate.kind,
                frozenset(line.coloured_labels for line in candidate.open_color_lines),
                tuple(sorted(candidate.closed_traces)),
            )

        own = key(sector)
        owner = int(sector.id) == min(
            int(candidate.id)
            for candidate in self.color_plan.sectors
            if key(candidate) == own
        )
        self._alias_owner_cache[int(sector.id)] = owner
        return owner

    def _singlet_cycle_closed_lines(
        self,
        sector_id: int,
        vertex: Vertex,
        ordered_external_labels: tuple[int, ...],
        right: ColorState | None = None,
    ) -> tuple[int, ...]:
        """The open-line labels of a colour singlet that closes a cycle of
        complete lines (``_singlet_cycle_labels`` admitted the merge), or
        that an adjoint current passes (``_passed_singlet_lines``)."""

        if not self._singlet_cycles:
            return ()
        sector = self._sector_by_id.get(sector_id)
        if sector is None:
            return ()
        if right is not None and self._singlet_passing_vertex(vertex) == 1:
            lines = sector.open_color_lines
            return tuple(
                sorted(
                    label
                    for group in right.line_groups
                    if group < len(lines)
                    for label in lines[group].coloured_labels
                )
            )
        if not self._singlet_cycle_vertex(vertex):
            return ()
        line_labels = {
            label for line in sector.open_color_lines for label in line.coloured_labels
        }
        closed = tuple(
            label for label in ordered_external_labels if label in line_labels
        )
        if not set(closed) & (self._line_start_labels | self._line_end_labels):
            return ()
        return closed

    def _lc_projected_basis_and_weights(
        self,
        left: ColorState,
        right: ColorState,
        vertex: Vertex,
        ordered_external_labels: tuple[int, ...],
        *,
        sector_support_label_variants: tuple[tuple[int, ...], ...] | None = None,
    ) -> tuple[tuple[tuple[str, ...], tuple[float, float]], ...]:
        basis_with_support = set(left.basis_key) | set(right.basis_key)
        inherited_support = _lc_sector_support(basis_with_support)
        basis = _without_lc_sector_support(basis_with_support)
        structure = self.model.vertex_color_structure(vertex)
        reps = tuple(abs(self.model.color_rep(pdg)) for pdg in vertex.particles)
        has_fierz_singlet = _LC_FIERZ_SINGLET_BASIS in basis
        if has_fierz_singlet:
            consumes_singlet_exchange = (
                structure == "fundamental-generator"
                and reps[2] == 3
                and sorted(reps[:2]) == [3, 8]
            )
            if not consumes_singlet_exchange:
                return ()
            basis.remove(_LC_FIERZ_SINGLET_BASIS)

        creates_fierz_projection = (
            structure == "fundamental-generator"
            and reps[:2] == (3, 3)
            and reps[2] == 8
            and not self._fundamental_line_auxiliary_ids
        )

        if (
            self._shared_lc_orderings
            and structure == "color-identity"
            and sorted(reps[:2]) == [3, 3]
            and reps[2] == 1
            and vertex.particles[2] not in self._fundamental_line_auxiliary_ids
        ):
            colored_labels = tuple(
                sorted(
                    label
                    for label in ordered_external_labels
                    if label in self._shared_lc_coloured_labels
                )
            )
            if colored_labels:
                basis.add(_lc_color_identity_closure_key(colored_labels))

        if self._shared_lc_orderings:
            support_label_variants = (
                (ordered_external_labels,)
                if sector_support_label_variants is None
                else sector_support_label_variants
            )
            compatible_sector_ids: set[int] = set()
            for support_labels in support_label_variants:
                compatible_sector_ids.update(
                    self._shared_lc_compatible_sector_ids(support_labels)
                )
            if inherited_support is not None:
                compatible_sector_ids.intersection_update(inherited_support)
            if not compatible_sector_ids:
                return ()
            all_sector_ids = set(self._sector_by_id)
            track_sector_support = (
                inherited_support is not None
                or creates_fierz_projection
                or (
                    self.color_plan.color_accuracy == "lc"
                    and compatible_sector_ids != all_sector_ids
                )
            )

            candidates: list[tuple[set[str], tuple[float, float], set[int]]] = []
            if creates_fierz_projection:
                fierz_sector_ids = (
                    self._lc_fierz_sector_ids(ordered_external_labels)
                    & compatible_sector_ids
                )
                ordinary_sector_ids = compatible_sector_ids - fierz_sector_ids
                if ordinary_sector_ids:
                    candidates.append((set(basis), (1.0, 0.0), ordinary_sector_ids))
                if fierz_sector_ids:
                    fierz_basis = set(basis)
                    fierz_basis.add(_LC_FIERZ_SINGLET_BASIS)
                    candidates.append(
                        (
                            fierz_basis,
                            (1.0 / 3.0, 0.0),
                            fierz_sector_ids,
                        )
                    )
            else:
                candidates.append((set(basis), (1.0, 0.0), compatible_sector_ids))

            projections: list[tuple[tuple[str, ...], tuple[float, float]]] = []
            for candidate_basis, weight, support in candidates:
                if track_sector_support and support != all_sector_ids:
                    candidate_basis.add(_lc_sector_support_key(support))
                if not self._shared_lc_basis_has_compatible_sector(
                    candidate_basis,
                    ordered_external_labels=ordered_external_labels,
                ):
                    continue
                projections.append((tuple(sorted(candidate_basis)), weight))
            return tuple(projections)

        if creates_fierz_projection and self._lc_labels_close_one_open_line(
            ordered_external_labels
        ):
            basis.add(_LC_FIERZ_SINGLET_BASIS)
            return ((tuple(sorted(basis)), (1.0 / 3.0, 0.0)),)
        return ((tuple(sorted(basis)), (1.0, 0.0)),)

    def _shared_lc_compatible_sector_ids(
        self,
        ordered_external_labels: tuple[int, ...],
    ) -> set[int]:
        colored = tuple(
            label
            for label in ordered_external_labels
            if label in self._shared_lc_coloured_labels
        )
        if not colored:
            return set(self._sector_by_id)
        return set(self._shared_lc_sector_ids_by_segment.get(colored, ()))

    def _lc_fierz_sector_ids(
        self,
        ordered_external_labels: tuple[int, ...],
    ) -> set[int]:
        colored = tuple(
            label
            for label in ordered_external_labels
            if label in self._shared_lc_coloured_labels
        )
        labels = set(colored)
        sector_ids: set[int] = set()
        if not labels:
            return sector_ids
        for sector, words in self._shared_lc_words_by_sector:
            if not any(_word_contains_ordered_segment(word, colored) for word in words):
                continue
            complete_groups = tuple(
                set(group)
                for group in sector.line_label_groups
                if set(group).issubset(labels)
            )
            if complete_groups and set().union(*complete_groups) == labels:
                sector_ids.add(int(sector.id))
        return sector_ids

    def _shared_lc_basis_has_compatible_sector(
        self,
        basis_keys: Iterable[str],
        *,
        ordered_external_labels: Iterable[int] = (),
    ) -> bool:
        basis_tuple = tuple(basis_keys)
        closures = _lc_color_identity_closures(basis_tuple)
        support = _lc_sector_support(basis_tuple)
        colored_segment = tuple(
            label
            for label in ordered_external_labels
            if label in self._shared_lc_coloured_labels
        )
        sector_ids = (
            self._shared_lc_sector_ids_by_segment.get(colored_segment, ())
            if colored_segment
            else tuple(self._sector_by_id)
        )
        return any(
            sector is not None
            and (support is None or sector_id in support)
            and _lc_color_identity_closures_compatible(closures, sector)
            for sector_id in sector_ids
            for sector in (self._sector_by_id.get(sector_id),)
        )

    def _lc_labels_close_one_open_line(
        self,
        ordered_external_labels: tuple[int, ...],
    ) -> bool:
        colored = tuple(
            label
            for label in ordered_external_labels
            if label in self._shared_lc_coloured_labels
        )
        if not colored:
            return False
        return bool(self._lc_fierz_sector_ids(colored))

    def _closed_line_groups(
        self,
        sector_id: int,
        ordered_external_labels: tuple[int, ...],
    ) -> frozenset[int]:
        """Line groups of ``sector_id`` whose labels all lie in a merge result."""

        sector = self._sector_by_id.get(sector_id)
        if sector is None:
            return frozenset()
        labels = set(ordered_external_labels)
        return frozenset(
            index
            for index, group in enumerate(sector.line_label_groups)
            if labels.issuperset(group)
        )

    def _singlet_vertex_orientation_allowed(
        self,
        sector_id: int | None,
        left_groups: set[int],
        right_groups: set[int],
    ) -> bool:
        """Whether a singlet vertex joining complete lines has its kept orientation.

        A colour-singlet vertex whose legs carry three disjoint sets of complete
        lines (WWA or WWZ between three quark lines) has the same colour factor
        in both cyclic orders of those legs, and the sector's line orders admit
        it once in each: in a line order the two non-root legs are merged
        adjacent, left before right, and the root side holds every other line,
        so the line order shows the legs as (left, right, rest). Only the order
        whose smallest line labels increase cyclically is kept. A vertex with
        no coloured root side has a single order. Only open lines count: the
        closed traces of a lines-and-traces sector are not part of its line
        order, and a singlet carrying them merges in the one order
        ``ordered_combination_labels`` keeps (``_closed_trace_groups``).
        """

        sector = None if sector_id is None else self._sector_by_id.get(sector_id)
        if sector is None:
            return True
        lines = sector.line_label_groups
        open_lines = (
            len(sector.open_color_lines)
            if sector.kind == "lines-and-traces"
            else len(lines)
        )

        def first_label(groups: Iterable[int]) -> int | None:
            labels = [
                label
                for group in groups
                if group < open_lines
                for label in lines[group]
            ]
            return min(labels) if labels else None

        rest = first_label(
            index
            for index in range(len(lines))
            if index not in left_groups and index not in right_groups
        )
        if rest is None:
            return True
        first = first_label(left_groups)
        second = first_label(right_groups)
        if first is None or second is None:
            return True
        return _cyclically_increasing(first, second, rest)

    def _singlet_contact_partial(
        self,
        left: ColorState,
        right: ColorState,
        vertex: Vertex,
    ) -> str | None:
        """The basis key of a partial colour-singlet contact merge, or ``None``.

        A merge of two colour-singlet inputs with disjoint complete lines into
        a four-point contact auxiliary records the left input's lines, so that
        the final merge out of the auxiliary knows all four legs
        (``_singlet_contact_orientation_allowed``).
        """

        if (
            vertex.particles[2] not in self._singlet_contact_auxiliary_ids
            or not left.line_groups
            or not right.line_groups
            or not set(left.line_groups).isdisjoint(right.line_groups)
            or self._particle_has_colour(vertex.particles[0])
            or self._particle_has_colour(vertex.particles[1])
        ):
            return None
        return _singlet_contact_partial_key(left.line_groups)

    def _require_four_point_singlet_contact(
        self,
        left: ColorState,
        right: ColorState,
        vertex: Vertex,
    ) -> None:
        """Refuse a larger colour-singlet contact vertex joining quark lines.

        Its merges would keep the three-leg orientation each, which depends
        on the closure sink as it did for four-point vertices
        (``_singlet_contact_orientation_allowed``); no such vertex has been
        checked against a reference, so it fails closed instead of building
        some diagrams twice or not at all.
        """

        if not self._nested_singlet_contact_auxiliary_ids.intersection(
            vertex.particles
        ):
            return
        left_groups = set(left.line_groups)
        right_groups = set(right.line_groups)
        sector = self._sector_by_id.get(left.sector_id)
        if (
            sector is not None
            and left_groups
            and right_groups
            and left_groups.isdisjoint(right_groups)
            and len(left_groups | right_groups) < len(sector.line_label_groups)
        ):
            raise ValueError(
                "colour-singlet contact vertices with more than four legs that "
                "join three or more quark lines are not supported at NLC or "
                f"full colour (vertex {vertex.kind}, particles {vertex.particles})"
            )

    def _distinguished_line(self, sector_id: int) -> int | None:
        """The line group that starts the sector's closure traversal."""

        if sector_id in self._distinguished_line_by_sector:
            return self._distinguished_line_by_sector[sector_id]
        sector = self._sector_by_id[sector_id]
        line: int | None = None
        if sector.kind == "open-lines":
            word = sector.canonical_closure_traversal_word(self.color_plan.process)
            line = next(
                (
                    index
                    for index, group in enumerate(sector.line_label_groups)
                    if word and word[0] in group
                ),
                None,
            )
        self._distinguished_line_by_sector[sector_id] = line
        return line

    def _singlet_contact_orientation_allowed(
        self,
        left: ColorState,
        right: ColorState,
        vertex: Vertex,
    ) -> bool:
        """Whether the final merge of a colour-singlet contact vertex is kept.

        A four-point colour-singlet vertex (WWZA, WWZZ, ...) is built by a
        partial merge of two legs ``x`` and ``y`` into the contact auxiliary
        and a final merge with a third leg ``z``; the fourth leg is the rest
        of the process, which holds the closure sink. In a line order the
        legs appear cyclically as (x, y, z, rest) or (z, x, y, rest), so a
        vertex whose four legs carry disjoint complete lines has the same
        colour factor in every order in which ``z`` is next to the rest, and
        the traversal sectors of one set of lines close on different sinks.

        While the line that starts the sector's traversal (the distinguished
        line) lies in the rest, the rest is the same leg in every traversal:
        the partial and the final merge each keep the cyclic orientation of a
        three-leg vertex (``_singlet_vertex_orientation_allowed``), and one of
        these orders remains. Otherwise the vertex is on the path from the
        distinguished line to the sink and the rest is the leg whose lines
        precede the distinguished line in the traversal. The order is then
        kept only if the rest has the largest smallest line label of the four
        legs, as the three-leg rule keeps it, and, where the distinguished
        line is the final leg, only with increasing labels inside the
        auxiliary. Every diagram is so built once over all traversal sectors;
        a vertex with a leg without coloured lines keeps the three-leg rule
        of both merges.
        """

        sector_id = left.sector_id
        partial = _singlet_contact_partial_groups(left.basis_key)
        auxiliary_first = partial is not None
        if partial is None:
            partial = _singlet_contact_partial_groups(right.basis_key)
        if partial is None:
            raise ValueError("colour-singlet contact merge without its partial legs")
        auxiliary, other = (left, right) if auxiliary_first else (right, left)
        x = set(partial)
        y = set(auxiliary.line_groups) - x
        z = (
            set()
            if self._particle_has_colour(vertex.particles[1 if auxiliary_first else 0])
            else set(other.line_groups)
        )
        kept = self._singlet_vertex_orientation_allowed(sector_id, x, y)
        if z and z.isdisjoint(x | y):
            kept = kept and (
                self._singlet_vertex_orientation_allowed(sector_id, x | y, z)
                if auxiliary_first
                else self._singlet_vertex_orientation_allowed(sector_id, z, x | y)
            )
        sector = self._sector_by_id.get(sector_id)
        if sector is None or not z or not z.isdisjoint(x | y):
            return kept
        lines = sector.line_label_groups
        rest = set(range(len(lines))) - x - y - z
        distinguished = self._distinguished_line(sector_id)
        if not rest or distinguished is None or distinguished in rest:
            return kept

        def first_label(groups: Iterable[int]) -> int:
            return min(label for group in groups for label in lines[group])

        if first_label(rest) < max(first_label(x), first_label(y), first_label(z)):
            return False
        if auxiliary_first:
            return distinguished in x
        return distinguished in z and first_label(x) < first_label(y)

    def _shared_lc_singlet_vertex_orientation_allowed(
        self,
        left_index: CurrentIndex,
        right_index: CurrentIndex,
        vertex: Vertex,
    ) -> bool:
        """``_singlet_vertex_orientation_allowed`` for shared LC orderings.

        Shared orderings carry no sector lines, but a colour-singlet current
        carries complete lines, so its coloured labels stand for them.
        """

        if self._loop_blocks or any(
            self._particle_has_colour(pdg) for pdg in vertex.particles[:2]
        ):
            return True
        left = self._shared_lc_coloured_labels.intersection(left_index.external_labels)
        right = self._shared_lc_coloured_labels.intersection(
            right_index.external_labels
        )
        if not left or not right or not left.isdisjoint(right):
            return True
        rest = self._shared_lc_coloured_labels - left - right
        if not rest:
            return True
        return _cyclically_increasing(min(left), min(right), min(rest))

    def _lc_combined_line_groups(
        self,
        left: ColorState,
        right: ColorState,
        vertex: Vertex,
        *,
        closed_groups: frozenset[int] = frozenset(),
        sector_id: int | None = None,
        singlet_orientation: bool = True,
    ) -> tuple[int, ...] | None:
        """Line groups of a merge, or ``None`` if the colour flow forbids it.

        A colour-singlet input joins a coloured one either inside the lines
        that input already carries (a singlet emitted and reabsorbed along
        one trace) or as complete lines of its own. Two inputs with different
        lines make a colour-singlet result only if those lines are complete
        in it. ``closed_groups`` are the lines of the sector whose labels all
        lie in the result: an electroweak boson or U(1)-like exchange between
        open lines keeps both lines' ends in place, and a singlet result of
        a line that absorbed such an exchange closes both lines. Two singlet
        inputs with disjoint complete lines keep one cyclic orientation
        (``_singlet_vertex_orientation_allowed``) unless
        ``singlet_orientation`` is false: the two merges of a colour-singlet
        contact vertex decide theirs together at the final merge
        (``_singlet_contact_orientation_allowed``).
        """

        left_colored = self._particle_has_colour(vertex.particles[0])
        right_colored = self._particle_has_colour(vertex.particles[1])
        result_colored = self._particle_has_colour(vertex.particles[2])
        left_groups = set(left.line_groups)
        right_groups = set(right.line_groups)
        groups = left_groups | right_groups

        auxiliaries = self._fundamental_line_auxiliary_ids
        if (
            self._singlet_cycles
            and singlet_orientation
            and auxiliaries.intersection(vertex.particles)
            and all(
                pdg in auxiliaries or not self._particle_has_colour(pdg)
                for pdg in vertex.particles
            )
            and left_groups
            and right_groups
            and left_groups.isdisjoint(right_groups)
            and not self._singlet_vertex_orientation_allowed(
                sector_id, left_groups, right_groups
            )
        ):
            # A U(1)-subtraction auxiliary carries complete lines as a colour
            # singlet does: a merge of it with a singlet of other complete
            # lines (the HEFT H-aux-aux vertices of a singlet joining quark
            # lines) keeps one cyclic orientation, as an electroweak boson's.
            return None

        if left_colored != right_colored:
            colored_groups = left_groups if left_colored else right_groups
            singlet_groups = right_groups if left_colored else left_groups
            if (
                singlet_groups
                and colored_groups
                and not singlet_groups.issubset(colored_groups | closed_groups)
            ):
                return None
            return tuple(sorted(groups))

        if (
            not (left_colored and result_colored)
            and left_groups
            and right_groups
            and left_groups != right_groups
        ):
            if not groups.issubset(closed_groups):
                return None
            if (
                singlet_orientation
                and not left_colored
                and left_groups.isdisjoint(right_groups)
                and not self._closed_trace_groups(sector_id, left_groups)
                and not self._closed_trace_groups(sector_id, right_groups)
                and not self._singlet_vertex_orientation_allowed(
                    sector_id, left_groups, right_groups
                )
            ):
                return None
        return tuple(sorted(groups))

    def _closed_trace_groups(self, sector_id: int | None, groups: set[int]) -> bool:
        """Whether every group is a closed trace of a lines-and-traces sector.

        A colour singlet carrying complete closed traces merges with another
        singlet in the one order ``ordered_combination_labels`` keeps (lines
        before traces, traces in the order of the sector's blocks); a second,
        label-based choice of orientation could keep the other order and so
        lose the merge in both."""

        sector = None if sector_id is None else self._sector_by_id.get(sector_id)
        if sector is None or sector.kind != "lines-and-traces":
            return False
        first_trace = len(sector.open_color_lines)
        return bool(groups) and all(group >= first_trace for group in groups)

    def _line_trace_singlet_allowed(
        self,
        left: ColorState,
        right: ColorState,
        vertex: Vertex,
        ordered_external_labels: tuple[int, ...],
    ) -> bool:
        """In a plan with closed gluon traces beside open lines, two coloured
        currents merge into a colour singlet only if the singlet carries
        complete lines or traces of the sector: a gluon pair of an open line
        closed into a singlet is the trace sector's, not the line's."""

        if self._particle_has_colour(vertex.particles[2]) or not (
            self._particle_has_colour(vertex.particles[0])
            and self._particle_has_colour(vertex.particles[1])
        ):
            return True
        groups = set(left.line_groups) | set(right.line_groups)
        return groups.issubset(
            self._closed_line_groups(left.sector_id, ordered_external_labels)
        )

    def _particle_has_colour(self, pdg: int) -> bool:
        representation = _known_color_representation(self.model, pdg)
        return (
            representation is not None and representation != 1
        ) or pdg in self._fundamental_line_auxiliary_ids

    def closure_compatible(
        self,
        left: ColorState,
        right: ColorState,
        *,
        full_mask: int,
    ) -> tuple[ColorFlow, ...]:
        if left.accuracy != right.accuracy:
            return ()
        if not self.color_plan.sectors:
            return (
                ColorFlow(
                    state=ColorState(
                        accuracy=left.accuracy,
                        basis_key=tuple(
                            sorted(set(left.basis_key) | set(right.basis_key))
                        ),
                    )
                ),
            )
        if self._shared_single_trace:
            # Shared single-trace closure needs the endpoint order labels, not
            # just the state.  _build_amplitude_roots therefore calls
            # shared_single_trace_closure_flows() with full CurrentIndex data.
            return ()
        if left.sector_id != right.sector_id:
            return ()
        groups = tuple(sorted(set(left.line_groups) | set(right.line_groups)))
        sector = self._sector_by_id.get(left.sector_id)
        if sector is None:
            return (ColorFlow(state=left),)
        basis = tuple(sorted(set(left.basis_key) | set(right.basis_key)))
        if not _lc_color_identity_closures_compatible(
            _lc_color_identity_closures(basis),
            sector,
        ):
            return ()
        full_labels = set(_mask_labels(full_mask))
        sector_labels = set(sector.singlet_labels)
        for group in sector.line_label_groups:
            sector_labels.update(group)
        if full_labels and not full_labels.issubset(sector_labels):
            return ()
        return (
            ColorFlow(
                state=ColorState(
                    accuracy=left.accuracy,
                    sector_id=left.sector_id,
                    line_groups=groups,
                )
            ),
        )

    def _vertex_has_colour(self, vertex: Vertex) -> bool:
        key = (vertex.kind, *vertex.particles)
        cached = self._vertex_has_colour_cache.get(key)
        if cached is not None:
            return cached
        for pdg in vertex.particles:
            if self._particle_has_colour(pdg):
                self._vertex_has_colour_cache[key] = True
                return True
        self._vertex_has_colour_cache[key] = False
        return False

    def vertex_allowed_key(self) -> tuple[object, ...]:
        """Every input of ``vertex_allowed`` besides the model and the vertex:
        engines of one model with equal keys admit the same vertices."""

        return (
            self._loop_blocks,
            self._fundamental_fermion_pair_count >= 2,
            self._fundamental_line_auxiliary_ids,
        )

    def vertex_allowed(self, vertex: Vertex) -> bool:
        contains_fundamental_auxiliary = any(
            particle_id in self._fundamental_line_auxiliary_ids
            for particle_id in vertex.particles
        )
        if contains_fundamental_auxiliary:
            return self._loop_blocks or self._fundamental_fermion_pair_count >= 2
        if (
            self._fundamental_line_auxiliary_ids
            and self._fundamental_fermion_pair_count >= 2
            and self.model.vertex_color_structure(vertex) == "fundamental-generator"
        ):
            representations = tuple(
                self.model.color_rep(particle_id) for particle_id in vertex.particles
            )
            if representations.count(8) == 1 and sorted(
                abs(value) for value in representations if value != 8
            ) == [3, 3]:
                return representations in {
                    (3, 8, 3),
                    (8, -3, -3),
                    (-3, 3, 8),
                }
        return True

    def ordered_combination_allowed(
        self,
        left_index: CurrentIndex,
        right_index: CurrentIndex,
        vertex: Vertex,
    ) -> bool:
        if not self._vertex_has_colour(vertex):
            return True
        if self._shared_lc_orderings:
            return (
                self._shared_lc_ordered_combination_labels(
                    left_index,
                    right_index,
                )
                is not None
            )
        sector = self._sector_by_id.get(left_index.color_state.sector_id)
        if sector is None:
            return True
        if sector.kind == "singlet" and all(
            not word for word in sector.admissible_traversal_words
        ):
            return True
        return any(
            _ordered_combination_matches_word(
                left_index.ordered_external_labels,
                right_index.ordered_external_labels,
                word,
            )
            for word in (
                (lambda words: (*words[0], *words[1]))(self._sector_words(sector))
            )
        )

    def ordered_combination_labels(
        self,
        left_index: CurrentIndex,
        right_index: CurrentIndex,
        vertex: Vertex,
    ) -> tuple[int, ...] | None:
        closed = (
            _closed_line_labels(left_index.color_state.basis_key)
            | _closed_line_labels(right_index.color_state.basis_key)
            if self._singlet_cycles
            else frozenset()
        )
        cache_key = (
            left_index.color_state.sector_id,
            left_index.ordered_external_labels,
            right_index.ordered_external_labels,
            vertex.kind,
            *vertex.particles,
            *((tuple(sorted(closed)),) if closed else ()),
        )
        if cache_key in self._ordered_combination_labels_cache:
            return self._ordered_combination_labels_cache[cache_key]
        proposed = (
            *left_index.ordered_external_labels,
            *right_index.ordered_external_labels,
        )
        singlet_order = self._singlet_order_allowed(
            left_index,
            right_index,
            vertex,
        )
        if not singlet_order:
            self._ordered_combination_labels_cache[cache_key] = None
            return None
        if self._shared_single_trace:
            segment = (
                *left_index.ordered_external_labels,
                *right_index.ordered_external_labels,
            )
            labels = segment if segment in self._shared_single_trace_segments else None
            self._ordered_combination_labels_cache[cache_key] = labels
            return labels
        if self._loop_blocks and not self._loop_block_trace_orientation_allowed(
            left_index, right_index, vertex
        ):
            self._ordered_combination_labels_cache[cache_key] = None
            return None
        if self._loop_blocks and self._loop_block_absorbing_sides(vertex) is not None:
            # The singlet's complete strings become closed lines
            # (``_loop_block_flows``), so only the coloured input's word must
            # be a block word.
            labels = (
                proposed
                if set(proposed)
                <= self._shared_lc_coloured_labels | self._shared_lc_singlet_labels
                else None
            )
            if labels is not None:
                coloured = self._coloured(proposed)
                extras = tuple(sorted(set(proposed) - set(coloured)))
                labels = (*coloured, *extras)
            self._ordered_combination_labels_cache[cache_key] = labels
            return labels
        if self._shared_lc_orderings:
            labels = (
                self._shared_lc_ordered_combination_labels(left_index, right_index)
                if self._shared_lc_singlet_vertex_orientation_allowed(
                    left_index, right_index, vertex
                )
                else None
            )
            self._ordered_combination_labels_cache[cache_key] = labels
            return labels
        sector = self._sector_by_id.get(left_index.color_state.sector_id)
        if sector is None:
            self._ordered_combination_labels_cache[cache_key] = proposed
            return proposed
        if self._singlet_cycles:
            cycle = self._singlet_cycle_labels(
                sector, left_index, right_index, vertex, closed
            )
            if cycle is not None:
                labels = cycle or None
                self._ordered_combination_labels_cache[cache_key] = labels
                return labels
            passed = self._passed_singlet_lines(sector, left_index, right_index, vertex)
            if passed is None:
                self._ordered_combination_labels_cache[cache_key] = None
                return None
            closed = closed | passed
        # Lines that a colour singlet closed into a cycle take no place in the
        # word: the merge is ordered on the others and carries them along.
        left_labels = tuple(
            label for label in left_index.ordered_external_labels if label not in closed
        )
        right_labels = tuple(
            label
            for label in right_index.ordered_external_labels
            if label not in closed
        )
        proposed = (*left_labels, *right_labels)
        base_words, cycle_words = self._sector_words(sector)
        for word, whole in _ordered_combination_words(
            sector, (*base_words, *cycle_words)
        ):
            if closed:
                word = tuple(label for label in word if label not in closed)
            segment = _ordered_combination_segment(
                left_labels,
                right_labels,
                word,
            )
            if segment is None:
                continue
            if whole is not None and set(segment) == set(whole):
                # A merge over the whole trace splits it into two arcs; each
                # split is kept once (the left arc holds the trace's first
                # label) and spelled in the trace's own rotation.
                if whole[0] not in left_index.ordered_external_labels:
                    continue
                segment = whole
            word_labels = set(word)
            extras = tuple(
                sorted(label for label in proposed if label not in word_labels)
            )
            if not _line_local_singlet_extras_allowed(segment, extras, sector):
                continue
            if (
                sector.kind == "lines-and-traces"
                and self._particle_has_colour(vertex.particles[2])
                and any(set(segment) == set(trace) for trace in sector.closed_traces)
            ):
                # A complete closed trace closes into a colour singlet; a
                # coloured current over its whole word is an open adjoint
                # string of its gluons (f^{abc} T^c), not the trace.
                continue
            if sector.kind == "lines-and-traces" and not _closed_traces_from_one_input(
                sector,
                extras,
                left_index.ordered_external_labels,
                right_index.ordered_external_labels,
                left_coloured=self._particle_has_colour(left_index.particle_id),
                right_coloured=self._particle_has_colour(right_index.particle_id),
            ):
                continue
            labels = (*segment, *sorted({*extras, *closed}))
            self._ordered_combination_labels_cache[cache_key] = labels
            return labels
        labels = (
            self._singlet_cycle_arc_labels(
                sector, left_index, right_index, left_labels, right_labels, closed
            )
            if self._singlet_cycles and self._adjoint_result(vertex)
            else None
        )
        self._ordered_combination_labels_cache[cache_key] = labels
        return labels

    @property
    def singlet_cycles(self) -> bool:
        return self._singlet_cycles

    def _singlet_cycle_vertex(self, vertex: Vertex) -> bool:
        """A colour-identity vertex closing two adjoint currents into a colour
        singlet (the HEFT ``H g g``; the last merge of its contact trees)."""

        cached = self._singlet_cycle_vertex_cache.get(vertex)
        if cached is not None:
            return cached
        reps = tuple(
            _known_color_representation(self.model, pdg) for pdg in vertex.particles
        )
        closes = (
            reps[0] in (8, -8)
            and reps[1] in (8, -8)
            and reps[2] == 1
            and vertex.particles[2] not in self._fundamental_line_auxiliary_ids
            and self.model.vertex_color_structure(vertex) == "color-identity"
        )
        self._singlet_cycle_vertex_cache[vertex] = closes
        return closes

    def _adjoint_result(self, vertex: Vertex) -> bool:
        return _known_color_representation(self.model, vertex.particles[2]) in (8, -8)

    def _line_pieces(
        self, sector: LCColorSector, labels: tuple[int, ...]
    ) -> list[tuple[int, ...]] | None:
        """Split labels on open lines into maximal runs of consecutive labels
        of one line, or ``None`` if a label is on no line or a run breaks
        anywhere but between a line's end and a line's start (a string
        boundary)."""

        place: dict[int, tuple[int, int]] = {}
        for index, line in enumerate(sector.open_color_lines):
            for position, label in enumerate(line.coloured_labels):
                place[label] = (index, position)
        pieces: list[list[int]] = []
        for label in labels:
            where = place.get(label)
            if where is None:
                return None
            if pieces:
                last = place[pieces[-1][-1]]
                if where == (last[0], last[1] + 1):
                    pieces[-1].append(label)
                    continue
                if (
                    pieces[-1][-1] not in self._line_end_labels
                    or label not in self._line_start_labels
                ):
                    return None
            pieces.append([label])
        return [tuple(piece) for piece in pieces]

    def _adjoint_string(
        self,
        sector: LCColorSector,
        labels: tuple[int, ...],
        *,
        boundary: bool = True,
    ) -> bool:
        """Whether labels on open lines spell the colour string of an adjoint
        current: a line's end part, whole lines, a line's start part, or
        gluons of one line (the string leaves the gluon's index into a gluon
        or a line's antifundamental end and returns from a gluon or a line's
        fundamental start). ``boundary``: the string crosses at least one
        line boundary."""

        pieces = self._line_pieces(sector, labels) if labels else None
        return (
            pieces is not None
            and (len(pieces) > 1 or not boundary)
            and labels[0] not in self._line_start_labels
            and labels[-1] not in self._line_end_labels
        )

    def _singlet_cycle_arc_labels(
        self,
        sector: LCColorSector,
        left_index: CurrentIndex,
        right_index: CurrentIndex,
        left_labels: tuple[int, ...],
        right_labels: tuple[int, ...],
        closed: frozenset[int],
    ) -> tuple[int, ...] | None:
        """The labels of an adjoint merge whose string crosses line boundaries
        in an order that is no segment of the word: a string of a cycle that
        a colour singlet closes from complete lines (``d~ d > t~ t g``: the d
        pair's gluon spells ``(2, 1)``, the cycle of the line ``(1, 5, 2)``),
        or of a string whose lines between have closed into such a singlet.
        Only adjoint merges extend it; it enters a quark line when the word
        holds it, or closes into the singlet (``_singlet_cycle_labels``)."""

        if sector.kind not in {"open-lines", "lines-and-traces"}:
            return None
        line_labels = {
            label for line in sector.open_color_lines for label in line.coloured_labels
        }
        left = tuple(label for label in left_labels if label in line_labels)
        right = tuple(label for label in right_labels if label in line_labels)
        string = (*left, *right)
        extras = tuple(
            sorted(
                label
                for label in (*left_labels, *right_labels)
                if label not in line_labels
            )
        )
        if (
            not left
            or not right
            or not self._adjoint_string(sector, string)
            or not self._cycle_extras_allowed(sector, extras, left_index, right_index)
        ):
            return None
        return (*string, *sorted({*extras, *closed}))

    def _cycle_extras_allowed(
        self,
        sector: LCColorSector,
        extras: tuple[int, ...],
        left_index: CurrentIndex,
        right_index: CurrentIndex,
    ) -> bool:
        """The labels a singlet-cycle merge carries beside its open-line
        labels are colour singlets and whole closed traces, each trace from
        one input (as beside a word segment)."""

        return _line_local_singlet_extras_allowed((), extras, sector) and (
            sector.kind != "lines-and-traces"
            or _closed_traces_from_one_input(
                sector,
                extras,
                left_index.ordered_external_labels,
                right_index.ordered_external_labels,
                left_coloured=self._particle_has_colour(left_index.particle_id),
                right_coloured=self._particle_has_colour(right_index.particle_id),
            )
        )

    def _singlet_cycle_labels(
        self,
        sector: LCColorSector,
        left_index: CurrentIndex,
        right_index: CurrentIndex,
        vertex: Vertex,
        closed: frozenset[int],
    ) -> tuple[int, ...] | None:
        """The labels of a colour singlet closed from two adjoint currents
        whose strings cross line boundaries, ``()`` if the merge is refused,
        or ``None`` if the rule does not apply (no such vertex, or strings of
        gluons alone: the closed-trace rules decide).

        The two strings, read one after the other and around, are a cycle of
        complete lines: the colour of the singlet is the product of those
        lines, which take no place in the word from then on (they are carried
        as closed lines, ``_CLOSED_LINES_PREFIX``). The two input orders give
        one singlet: the order whose left string holds the cycle's smallest
        line start is kept.
        """

        if not self._singlet_cycle_vertex(vertex) or sector.kind not in {
            "open-lines",
            "lines-and-traces",
        }:
            return None
        line_labels = {
            label for line in sector.open_color_lines for label in line.coloured_labels
        }
        left = tuple(
            label
            for label in left_index.ordered_external_labels
            if label in line_labels and label not in closed
        )
        right = tuple(
            label
            for label in right_index.ordered_external_labels
            if label in line_labels and label not in closed
        )
        if not (set(left) | set(right)) & (
            self._line_start_labels | self._line_end_labels
        ):
            return None
        cycle = (*left, *right)
        starts = [label for label in cycle if label in self._line_start_labels]
        if (
            not starts
            or min(starts) not in left
            or not self._adjoint_string(sector, left, boundary=False)
            or not self._adjoint_string(sector, right, boundary=False)
        ):
            return ()
        first = cycle.index(min(starts))
        pieces = self._line_pieces(sector, cycle[first:] + cycle[:first])
        lines = {line.coloured_labels for line in sector.open_color_lines}
        if pieces is None or not all(piece in lines for piece in pieces):
            return ()
        others = tuple(
            label
            for label in (
                *left_index.ordered_external_labels,
                *right_index.ordered_external_labels,
            )
            if label not in cycle and label not in closed
        )
        if not self._cycle_extras_allowed(sector, others, left_index, right_index):
            return ()
        return tuple(sorted({*cycle, *others, *closed}))

    def _loop_block_trace_orientation_allowed(
        self,
        left_index: CurrentIndex,
        right_index: CurrentIndex,
        vertex: Vertex,
    ) -> bool:
        """One input order of merges whose two orders give one colour state.

        Closing two adjoint words into a colour singlet gives the same trace
        in both orders; a closed colour singlet carrying traces (an empty open
        word) inherits the other input's word in both orders. Like colour
        singlets (``_singlet_order_allowed``), such merges keep one order: the
        closing with the smaller first label on the left, a closed singlet on
        the right of a coloured input.

        So do the merges of a colour singlet whose complete strings become
        closed lines (``_loop_block_absorbing_sides``): the singlet on the
        right. U(1)-projection singlets (the U(1)-subtraction auxiliary and
        the identity contact lines) are the exception, as both orders are
        distinct terms of the stage they replace a leg of; a closing that
        takes the auxiliary on the right keeps the pattern whose replaced
        input has the larger first label (``synthesize_u1_projections``).

        So does a merge of two colour singlets into a colour singlet whose
        inputs both carry coloured labels (WWA, WWZ or HZZ joining bosons of
        different quark lines, or a four-point contact's partial or final
        merge): both orders concatenate the same complete strings into two
        words of one colour factor, which the loop seeds read as two blocks
        of one current, each holding the vertex's trees. It keeps the smaller
        first coloured label on the left, as a closing does. A merge of two
        colour singlets with an input without coloured labels keeps one order
        by ``_singlet_order_allowed``, so each merge of a four-point
        colour-singlet contact (into its auxiliary and out of it) keeps one
        order, and the contact enters a block current once per assignment of
        its legs, as in the Born (``_singlet_contact_orientation_allowed``).
        U(1)-projection singlets keep both orders here too.
        """

        left = self._coloured(left_index.ordered_external_labels)
        right = self._coloured(right_index.ordered_external_labels)
        state = left_index.color_state
        if (state.traces or state.lines) and not left and right:
            return False
        result = vertex.particles[2]
        absorbing = self._loop_block_absorbing_sides(vertex)
        if absorbing is not None:
            singlet = vertex.particles[0 if absorbing[0] else 1]
            if not self._is_u1_projection_singlet(singlet):
                return not absorbing[0]
            if (
                absorbing[1]
                and result not in self._fundamental_line_auxiliary_ids
                and self._loop_representation(result) == 1
                and self._is_physical_adjoint(vertex.particles[0])
            ):
                return bool(left and right) and min(left) < min(right)
            return True
        if (
            not left
            or not right
            or result in self._fundamental_line_auxiliary_ids
            or _known_color_representation(self.model, result) != 1
        ):
            return True
        inputs = [
            _known_color_representation(self.model, pdg) for pdg in vertex.particles[:2]
        ]
        if inputs == [8, 8] or (
            inputs == [1, 1]
            and not any(self._is_u1_projection_singlet(pdg) for pdg in vertex.particles)
        ):
            return min(left) < min(right)
        return True

    def _coloured(self, labels: Iterable[int]) -> tuple[int, ...]:
        return tuple(
            label for label in labels if label in self._shared_lc_coloured_labels
        )

    @property
    def builds_loop_blocks(self) -> bool:
        """Whether this engine orders the merges of a loop-block DAG."""

        return bool(self._loop_blocks)

    def singlet_order_allowed(
        self,
        left_index: CurrentIndex,
        right_index: CurrentIndex,
        vertex: Vertex,
    ) -> bool:
        """Whether a merge keeps this input order under the colour-singlet
        rule of :meth:`ordered_combination_labels`: a colour-singlet input on
        the right of a coloured one, two singlets by their largest label."""

        return self._singlet_order_allowed(left_index, right_index, vertex)

    def _singlet_order_allowed(
        self,
        left_index: CurrentIndex,
        right_index: CurrentIndex,
        vertex: Vertex,
    ) -> bool:
        left_singlet = (
            self._all_external_labels_color_singlet(left_index.external_labels)
            or self._closed_trace_singlet(left_index)
            or self._closed_line_singlet(left_index)
        )
        right_singlet = (
            self._all_external_labels_color_singlet(right_index.external_labels)
            or self._closed_trace_singlet(right_index)
            or self._closed_line_singlet(right_index)
        )
        if left_singlet and not right_singlet:
            return False
        if left_singlet and right_singlet:
            return max(left_index.external_labels) < max(right_index.external_labels)
        return True

    def _closed_line_singlet(self, index: CurrentIndex) -> bool:
        """A colour-singlet current whose coloured labels are lines it closed
        into a cycle (``_singlet_cycle_labels``) and closed traces: it joins
        a coloured current as a singlet does (one orientation)."""

        if not self._singlet_cycles or self._particle_has_colour(index.particle_id):
            return False
        closed = _closed_line_labels(index.color_state.basis_key)
        if not closed:
            return False
        sector = self._sector_by_id.get(index.color_state.sector_id)
        traced = (
            {label for trace in sector.closed_traces for label in trace}
            if sector is not None
            else set()
        )
        return all(
            label in closed
            or label in traced
            or self._label_is_color_singlet.get(label, False)
            for label in index.external_labels
        )

    def _closed_trace_singlet(self, index: CurrentIndex) -> bool:
        """A colour-singlet current of a plan with closed gluon traces whose
        coloured labels are complete closed traces of its sector: it joins
        the open lines as a singlet does (one orientation)."""

        if not self._line_trace_plan or self._particle_has_colour(index.particle_id):
            return False
        sector = self._sector_by_id.get(index.color_state.sector_id)
        if sector is None or sector.kind != "lines-and-traces":
            return False
        coloured = {
            label
            for label in index.external_labels
            if not self._label_is_color_singlet.get(label, False)
        }
        traced = {label for trace in sector.closed_traces for label in trace}
        return (
            bool(coloured)
            and coloured <= traced
            and all(
                set(trace) <= coloured or not (set(trace) & coloured)
                for trace in sector.closed_traces
            )
        )

    def _all_external_labels_color_singlet(self, labels: Iterable[int]) -> bool:
        for label in labels:
            is_singlet = self._label_is_color_singlet.get(label)
            if is_singlet is None:
                return False
            if not is_singlet:
                return False
        return True

    def ordered_closure_allowed(
        self,
        left_index: CurrentIndex,
        right_index: CurrentIndex,
    ) -> bool:
        if self._shared_single_trace:
            return (
                *left_index.ordered_external_labels,
                *right_index.ordered_external_labels,
            ) in self._shared_single_trace_word_set
        if self._shared_lc_orderings:
            return self._shared_lc_closure_word(left_index, right_index) is not None
        if left_index.color_state.sector_id != right_index.color_state.sector_id:
            return False
        sector = self._sector_by_id.get(left_index.color_state.sector_id)
        if sector is None:
            return True
        if sector.kind == "singlet" and all(
            not word for word in sector.admissible_traversal_words
        ):
            return True
        if self._singlet_cycles and not self._cycle_closure_allowed(
            sector, left_index, right_index
        ):
            return False
        if sector.kind in {"open-lines", "lines-and-traces"}:
            word = sector.canonical_closure_traversal_word(self.color_plan.process)
            if not word and sector.closed_traces:
                return _traces_only_closure_allowed(
                    sector,
                    left_index.ordered_external_labels,
                    right_index.ordered_external_labels,
                )
            return _closure_combination_matches_word(
                _labels_projected_to_word(
                    left_index.ordered_external_labels,
                    word,
                ),
                _labels_projected_to_word(
                    right_index.ordered_external_labels,
                    word,
                ),
                word,
            )
        return any(
            _closure_combination_matches_word(
                _labels_projected_to_word(left_index.ordered_external_labels, word),
                _labels_projected_to_word(right_index.ordered_external_labels, word),
                word,
            )
            for word in sector.admissible_traversal_words
        )

    def shared_single_trace_closure_flows(
        self,
        left_index: CurrentIndex,
        right_index: CurrentIndex,
    ) -> tuple[ColorFlow, ...]:
        if not self._shared_single_trace:
            return ()
        closure_word = (
            *left_index.ordered_external_labels,
            *right_index.ordered_external_labels,
        )
        return tuple(
            ColorFlow(
                state=ColorState(
                    accuracy=self.color_plan.color_accuracy,
                    sector_id=sector_id,
                    line_groups=(0,),
                )
            )
            for sector_id in self._shared_single_trace_closure_sector_ids_by_word.get(
                closure_word,
                (),
            )
        )

    @property
    def shared_single_trace(self) -> bool:
        return self._shared_single_trace

    def shared_lc_closure_flows(
        self,
        left_index: CurrentIndex,
        right_index: CurrentIndex,
    ) -> tuple[ColorFlow, ...]:
        if not self._shared_lc_orderings:
            return ()
        flows: list[ColorFlow] = []
        closure = self._shared_lc_closure(left_index, right_index)
        if closure is None:
            return ()
        _word, sector_ids = closure
        for sector_id in sector_ids:
            flows.append(
                ColorFlow(
                    state=ColorState(
                        accuracy=self.color_plan.color_accuracy,
                        sector_id=sector_id,
                        line_groups=(0,),
                    )
                )
            )
        return tuple(flows)

    @property
    def shared_lc_orderings(self) -> bool:
        return self._shared_lc_orderings

    @property
    def shared_lc_all_ordering_symmetry(self) -> bool:
        return self._shared_lc_all_ordering_symmetry

    @property
    def shared_lc_fixed_sink_label(self) -> int | None:
        return self._shared_lc_fixed_sink_label

    def _shared_lc_ordered_combination_labels(
        self,
        left_index: CurrentIndex,
        right_index: CurrentIndex,
    ) -> tuple[int, ...] | None:
        proposed = (
            *left_index.ordered_external_labels,
            *right_index.ordered_external_labels,
        )
        return self._shared_lc_ordered_proposed_labels(proposed)

    def shared_lc_ordered_proposed_labels(
        self,
        proposed: Iterable[int],
        *,
        allow_reversed: bool = False,
    ) -> tuple[int, ...] | None:
        if not self._shared_lc_orderings:
            return None
        return self._shared_lc_ordered_proposed_labels(
            tuple(proposed),
            allow_reversed=allow_reversed,
        )

    def _shared_lc_ordered_proposed_labels(
        self,
        proposed: tuple[int, ...],
        *,
        allow_reversed: bool = False,
    ) -> tuple[int, ...] | None:
        cache = self._shared_lc_proposed_labels_cache
        cache_key = (proposed, allow_reversed)
        if cache is not None and cache_key in cache:
            return cache[cache_key]
        coloured_segment = tuple(
            label for label in proposed if label in self._shared_lc_coloured_labels
        )
        extras = tuple(
            sorted(
                label
                for label in proposed
                if label not in self._shared_lc_coloured_labels
            )
        )
        result: tuple[int, ...] | None
        if extras and not set(extras).issubset(self._shared_lc_singlet_labels):
            result = None
        elif not coloured_segment:
            result = extras
        elif self._loop_blocks:
            result = (
                (*coloured_segment, *extras)
                if self._loop_block_word_open_ends(coloured_segment) is not None
                else None
            )
        elif coloured_segment not in self._shared_lc_segments:
            reversed_segment = tuple(reversed(coloured_segment))
            if not (allow_reversed and reversed_segment in self._shared_lc_segments):
                result = None
            else:
                result = (*coloured_segment, *extras)
        else:
            result = (*coloured_segment, *extras)
        if cache is not None:
            cache[cache_key] = result
        return result

    def _shared_lc_closure_word(
        self,
        left_index: CurrentIndex,
        right_index: CurrentIndex,
    ) -> tuple[int, ...] | None:
        closure = self._shared_lc_closure(left_index, right_index)
        return None if closure is None else closure[0]

    def _shared_lc_closure(
        self,
        left_index: CurrentIndex,
        right_index: CurrentIndex,
    ) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
        left_word = tuple(
            label
            for label in left_index.ordered_external_labels
            if label in self._shared_lc_coloured_labels
        )
        right_word = tuple(
            label
            for label in right_index.ordered_external_labels
            if label in self._shared_lc_coloured_labels
        )
        if not left_word or not right_word:
            return None
        candidates = [(*left_word, *right_word)]
        if self.color_plan.color_accuracy != "lc":
            candidates.append((*right_word, *left_word))
        word = next(
            (
                candidate
                for candidate in candidates
                if candidate in self._shared_lc_sector_ids_by_word
            ),
            None,
        )
        if word is None:
            return None
        sector_ids = self._shared_lc_sector_ids_by_word[word]
        basis_keys = (
            *left_index.color_state.basis_key,
            *right_index.color_state.basis_key,
        )
        closures = _lc_color_identity_closures(basis_keys)
        support = _lc_sector_support(basis_keys)
        compatible_sector_ids = tuple(
            sector_id
            for sector_id in sector_ids
            if (sector := self._sector_by_id.get(sector_id)) is not None
            and (support is None or sector_id in support)
            and _lc_color_identity_closures_compatible(closures, sector)
        )
        if not compatible_sector_ids:
            return None
        return word, compatible_sector_ids


def _traces_only_closure_allowed(
    sector: LCColorSector,
    left_labels: tuple[int, ...],
    right_labels: tuple[int, ...],
) -> bool:
    """The closure of a sector of closed traces without an open line: the
    root closes exactly one trace, split over the two inputs on its own word
    (the trace of the closing leg, whose canonical word starts there); every
    other trace comes whole from one input, the colour singlet it closed into
    (``_closed_traces_from_one_input``)."""

    left, right = set(left_labels), set(right_labels)
    split = [
        trace
        for trace in sector.closed_traces
        if set(trace) & left and set(trace) & right
    ]
    if len(split) != 1:
        return False
    (trace,) = split
    # The trace is cyclic: its two inputs are arcs of any rotation of it.
    return any(
        _closure_combination_matches_word(
            _labels_projected_to_word(left_labels, rotation),
            _labels_projected_to_word(right_labels, rotation),
            rotation,
        )
        for rotation in (
            tuple(trace[start:]) + tuple(trace[:start]) for start in range(len(trace))
        )
    )


def _closed_traces_from_one_input(
    sector: LCColorSector,
    extras: tuple[int, ...],
    left_labels: tuple[int, ...],
    right_labels: tuple[int, ...],
    *,
    left_coloured: bool,
    right_coloured: bool,
) -> bool:
    """A closed trace outside the merged word comes whole from one input:
    the colour singlet it closed into, or a coloured current that took that
    singlet in (a second singlet-gluons vertex, ``H* g -> g``), whose labels
    then hold the trace and more. A coloured current over exactly a trace's
    labels is an open adjoint string of those gluons, not a closed trace (a
    coloured current holds a closed trace only through this check at its
    own creation). A gluon pair split over both inputs closes on the trace's
    own word instead (``_line_trace_singlet_allowed``)."""

    extra_set = set(extras)

    def carries(labels: tuple[int, ...], coloured: bool, trace: set[int]) -> bool:
        held = set(labels)
        return trace <= held and (not coloured or len(held) > len(trace))

    return all(
        carries(left_labels, left_coloured, set(trace))
        or carries(right_labels, right_coloured, set(trace))
        for trace in sector.closed_traces
        if set(trace) & extra_set
    )


def _ordered_combination_words(
    sector: LCColorSector, words: Iterable[tuple[int, ...]]
) -> tuple[tuple[tuple[int, ...], tuple[int, ...] | None], ...]:
    """The words a merge's labels may be a segment of, each with the closed
    trace it spells (None for an open-line word).

    A closed trace of a lines-and-traces sector is cyclic: a segment of any of
    its rotations is a current of that trace (the three gluons of
    ``tr(T^a T^b T^c)`` pair as ``a b``, ``b c`` and ``c a``), and the trace
    through the closure's root gluon ends at the root in one of them. A merge
    over the whole trace keeps each split of it into two arcs once. Traces of
    two gluons have one segment per orientation already."""

    if sector.kind != "lines-and-traces":
        return tuple((word, None) for word in words)
    traces = {tuple(trace) for trace in sector.closed_traces}
    expanded: list[tuple[tuple[int, ...], tuple[int, ...] | None]] = []
    for word in words:
        word = tuple(word)
        if word not in traces or len(word) < 3:
            expanded.append((word, None if word not in traces else word))
            continue
        for start in range(len(word)):
            expanded.append((word[start:] + word[:start], word))
    return tuple(expanded)
