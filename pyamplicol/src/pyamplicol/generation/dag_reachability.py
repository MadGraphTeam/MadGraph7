# SPDX-License-Identifier: 0BSD
"""Particle-species and coupling-order reachability for generic DAGs."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Mapping
from typing import TYPE_CHECKING, TypeVar

from ..models.base import CouplingOrders, Model, Vertex
from ..processes.ir import CanonicalProcessIR
from .dag_ordering import _labels_mask
from .dag_types import ColorState

if TYPE_CHECKING:
    from .dag_color import ColorEngine


def _normalize_coupling_order_limits(
    limits: Mapping[str, int] | None,
) -> dict[str, int]:
    if limits is None:
        return {}
    return {
        str(name).upper(): int(value)
        for name, value in limits.items()
        if int(value) >= 0
    }


def _coupling_orders_within_limits(
    orders: tuple[tuple[str, int], ...],
    limits: Mapping[str, int],
) -> bool:
    if not limits:
        return True
    order_map = {str(name).upper(): int(value) for name, value in orders}
    return all(order_map.get(name, 0) <= int(limit) for name, limit in limits.items())


def _combine_coupling_order_tuples(
    *orders: CouplingOrders,
) -> CouplingOrders:
    totals: dict[str, int] = {}
    for order_tuple in orders:
        for name, value in order_tuple:
            totals[str(name).upper()] = totals.get(str(name).upper(), 0) + int(value)
    return tuple(sorted((name, value) for name, value in totals.items() if value))


def _lc_line_groups_within_limit(
    color_state: ColorState,
    limit: int | None,
) -> bool:
    if limit is None or color_state.accuracy != "lc":
        return True
    return len(color_state.line_groups) <= limit


def _right_particles_by_left(
    model: Model,
    *,
    color_accuracy: str,
) -> dict[int, tuple[int, ...]]:
    rights: dict[int, set[int]] = {}
    for vertex in model.iter_vertices(color_accuracy=color_accuracy):
        rights.setdefault(vertex.particles[0], set()).add(vertex.particles[1])
    return {
        left: tuple(sorted(right_particles)) for left, right_particles in rights.items()
    }


def _closure_right_particles_by_left(
    model: Model,
    *,
    color_accuracy: str,
) -> dict[int, tuple[int, ...]]:
    """Return sparse vertex and direct-contraction partners by left species."""

    rights = {
        left: set(right_particles)
        for left, right_particles in _right_particles_by_left(
            model,
            color_accuracy=color_accuracy,
        ).items()
    }
    for particle in model.particles.values():
        rights.setdefault(particle.pdg, set()).add(particle.anti_pdg)
        rights.setdefault(particle.anti_pdg, set()).add(particle.pdg)
    return {
        left: tuple(sorted(right_particles)) for left, right_particles in rights.items()
    }


UsefulStateMap = dict[int, dict[int, frozenset[CouplingOrders]]]
_ReachabilityState = tuple[int, int, CouplingOrders]


def _useful_states_by_mask(
    process_ir: CanonicalProcessIR,
    model: Model,
    color_engine: ColorEngine,
    closure_candidate_splits: Iterable[tuple[int, int]],
    closure_reachable_masks: frozenset[int] | None,
    color_order_reachable_masks: frozenset[int] | None,
    *,
    max_coupling_orders: Mapping[str, int],
    ignored_particle_ids: frozenset[int],
    ignored_vertex_kinds: frozenset[int],
) -> UsefulStateMap:
    """Return current states that can feed at least one amplitude closure.

    The full current table is keyed by helicity, chirality, flavour flow and
    colour state.  This prepass intentionally ignores those expensive labels,
    but it keeps particle id and model coupling-order totals.  The order
    tracking lets user-supplied generic constraints such as ``QED=1`` prune
    impossible branches before the expensive helicity/current sweep, without
    recognizing any process family.  It is allowed to overestimate, but it must
    never depend on a process-family name.
    """

    full_mask = _labels_mask(leg.label for leg in process_ir.legs)
    possible: dict[int, dict[int, set[CouplingOrders]]] = {}
    for leg in process_ir.legs:
        if leg.outgoing_pdg is None:
            continue
        particle_id = int(leg.outgoing_pdg)
        if particle_id in ignored_particle_ids:
            continue
        possible.setdefault(1 << (leg.label - 1), {}).setdefault(
            particle_id,
            set(),
        ).add(())

    reverse_transitions: dict[
        _ReachabilityState,
        set[tuple[_ReachabilityState, _ReachabilityState]],
    ] = {}
    vertices_by_input: dict[tuple[int, int], tuple[Vertex, ...]] = {}
    right_particles_by_left = _right_particles_by_left(
        model,
        color_accuracy=process_ir.color_accuracy,
    )
    for mask in _masks_by_size(full_mask):
        if mask & (mask - 1) == 0 or mask == full_mask:
            continue
        if not _mask_allowed_by_reachability(
            mask,
            closure_reachable_masks,
            color_order_reachable_masks,
        ):
            continue
        for left_mask, right_mask in _ordered_splits(mask):
            if not (
                _mask_allowed_by_reachability(
                    left_mask,
                    closure_reachable_masks,
                    color_order_reachable_masks,
                )
                and _mask_allowed_by_reachability(
                    right_mask,
                    closure_reachable_masks,
                    color_order_reachable_masks,
                )
            ):
                continue
            left_species = possible.get(left_mask)
            right_species = possible.get(right_mask)
            if not left_species or not right_species:
                continue
            for left_particle, left_orders_set in tuple(left_species.items()):
                for right_particle in right_particles_by_left.get(left_particle, ()):
                    right_orders_set = right_species.get(right_particle)
                    if not right_orders_set:
                        continue
                    vertex_key = (left_particle, right_particle)
                    vertices = vertices_by_input.get(vertex_key)
                    if vertices is None:
                        vertices = model.vertices_accepting(
                            left_particle,
                            right_particle,
                            color_accuracy=process_ir.color_accuracy,
                        )
                        vertices_by_input[vertex_key] = vertices
                    for vertex in vertices:
                        if (
                            vertex.kind in ignored_vertex_kinds
                            or vertex.particles[2] in ignored_particle_ids
                            or not color_engine.vertex_allowed(vertex)
                            or model.skip_duplicate_vertex_orientation(vertex)
                        ):
                            continue
                        result_particle = vertex.particles[2]
                        for left_orders in tuple(left_orders_set):
                            for right_orders in tuple(right_orders_set):
                                coupling_orders = _combine_coupling_order_tuples(
                                    left_orders,
                                    right_orders,
                                    model.vertex_coupling_orders(vertex),
                                )
                                if not _coupling_orders_within_limits(
                                    coupling_orders,
                                    max_coupling_orders,
                                ):
                                    continue
                                possible.setdefault(mask, {}).setdefault(
                                    result_particle,
                                    set(),
                                ).add(coupling_orders)
                                reverse_transitions.setdefault(
                                    (mask, result_particle, coupling_orders),
                                    set(),
                                ).add(
                                    (
                                        (left_mask, left_particle, left_orders),
                                        (right_mask, right_particle, right_orders),
                                    )
                                )

    closure_right_particles_by_left = _closure_right_particles_by_left(
        model,
        color_accuracy=process_ir.color_accuracy,
    )
    useful: dict[int, dict[int, set[CouplingOrders]]] = {}
    for left_mask, right_mask in closure_candidate_splits:
        left_species = possible.get(left_mask)
        right_species = possible.get(right_mask)
        if not left_species or not right_species:
            continue
        for left_particle, left_orders_set in left_species.items():
            for right_particle in closure_right_particles_by_left.get(
                left_particle,
                (),
            ):
                right_orders_set = right_species.get(right_particle)
                if not right_orders_set:
                    continue
                if model.direct_contraction_possible(left_particle, right_particle):
                    for left_orders in left_orders_set:
                        for right_orders in right_orders_set:
                            total_orders = _combine_coupling_order_tuples(
                                left_orders,
                                right_orders,
                                (),
                            )
                            if not _coupling_orders_within_limits(
                                total_orders,
                                max_coupling_orders,
                            ):
                                continue
                            useful.setdefault(left_mask, {}).setdefault(
                                left_particle,
                                set(),
                            ).add(left_orders)
                            useful.setdefault(right_mask, {}).setdefault(
                                right_particle,
                                set(),
                            ).add(right_orders)
                for vertex in model.vertices_accepting(
                    left_particle,
                    right_particle,
                    color_accuracy=process_ir.color_accuracy,
                ):
                    if (
                        vertex.kind in ignored_vertex_kinds
                        or vertex.particles[2] in ignored_particle_ids
                        or not color_engine.vertex_allowed(vertex)
                        or model.skip_duplicate_vertex_orientation(vertex)
                    ):
                        continue
                    if model.closure_contraction_ir(vertex.particles[2]) is None:
                        continue
                    vertex_orders = model.vertex_coupling_orders(vertex)
                    for left_orders in left_orders_set:
                        for right_orders in right_orders_set:
                            total_orders = _combine_coupling_order_tuples(
                                left_orders,
                                right_orders,
                                vertex_orders,
                            )
                            if not _coupling_orders_within_limits(
                                total_orders,
                                max_coupling_orders,
                            ):
                                continue
                            useful.setdefault(left_mask, {}).setdefault(
                                left_particle,
                                set(),
                            ).add(left_orders)
                            useful.setdefault(right_mask, {}).setdefault(
                                right_particle,
                                set(),
                            ).add(right_orders)

    pending = deque(
        (mask, particle, orders)
        for mask, species_orders in useful.items()
        for particle, order_set in species_orders.items()
        for orders in order_set
    )
    while pending:
        result_state = pending.popleft()
        for left_state, right_state in reverse_transitions.get(result_state, ()):
            for parent_mask, parent_particle, parent_orders in (
                left_state,
                right_state,
            ):
                parent_useful = useful.setdefault(parent_mask, {}).setdefault(
                    parent_particle,
                    set(),
                )
                if parent_orders in parent_useful:
                    continue
                parent_useful.add(parent_orders)
                pending.append((parent_mask, parent_particle, parent_orders))

    return {
        mask: {
            particle: frozenset(orders)
            for particle, orders in species_orders.items()
            if orders
        }
        for mask, species_orders in useful.items()
        if species_orders
    }


_COMBINE_MISS = object()
_T = TypeVar("_T")
_Merge = tuple[tuple[int, frozenset[CouplingOrders]], ...]
_ScheduleEntry = tuple[int, tuple[int, ...], tuple[int, ...], int, tuple[int, ...]]


class _SweepView:
    """The model lookups of the closure-order sweep for one colour accuracy,
    limits, ignored particles and kinds, and vertex filter: each entry is a
    function of these and the model alone."""

    def __init__(
        self,
        tables: ClosureSweepTables,
        color_accuracy: str,
        max_coupling_orders: Mapping[str, int],
        ignored_particle_ids: frozenset[int],
        ignored_vertex_kinds: frozenset[int],
    ) -> None:
        self.tables = tables
        self.color_accuracy = color_accuracy
        self.limits = dict(max_coupling_orders)
        self.ignored_particle_ids = ignored_particle_ids
        self.ignored_vertex_kinds = ignored_vertex_kinds
        self.rights = tables.right_particles_by_left(color_accuracy)
        self.closure_rights = tables.closure_right_particles_by_left(color_accuracy)
        self._steps: dict[tuple[int, int], tuple[tuple[int, CouplingOrders], ...]] = {}
        self._closings: dict[
            tuple[int, int], tuple[bool, tuple[CouplingOrders, ...]]
        ] = {}
        self._combined: dict[
            tuple[CouplingOrders, CouplingOrders, CouplingOrders],
            CouplingOrders | None,
        ] = {}
        self._species_ids: dict[
            tuple[tuple[int, frozenset[CouplingOrders]], ...], int
        ] = {}
        self._species_by_id: list[Mapping[int, Iterable[CouplingOrders]]] = []
        self.merges: dict[tuple[int, int], _Merge] = {}
        # A leg set's species map (and number) reads only its allowed subsets
        # and the particles of its legs: shared, never changed once stored.
        self.currents: dict[
            tuple[int, tuple[int | None, ...]],
            tuple[dict[int, set[CouplingOrders]] | None, int | None],
        ] = {}

    def species_id(self, species: Mapping[int, Iterable[CouplingOrders]]) -> int:
        """One number per species map (in its order), for ``merge``."""

        key = tuple(
            (particle, frozenset(orders)) for particle, orders in species.items()
        )
        found = self._species_ids.get(key)
        if found is None:
            found = self._species_ids[key] = len(self._species_ids)
            self._species_by_id.append(species)
        return found

    def merge(
        self,
        left_id: int,
        right_id: int,
        vertex_allowed: Callable[[Vertex], bool] | None,
    ) -> _Merge:
        """What combining a current of the species map ``left_id`` with one of
        ``right_id`` adds: each result particle, in the order the sweep
        reaches it, with its orders."""

        key = (left_id, right_id)
        found = self.merges.get(key)
        if found is None:
            left_species = self._species_by_id[left_id]
            right_species = self._species_by_id[right_id]
            added: dict[int, set[CouplingOrders]] = {}
            for left_particle, left_orders_set in left_species.items():
                for right_particle in self.rights.get(left_particle, ()):
                    right_orders_set = right_species.get(right_particle)
                    if not right_orders_set:
                        continue
                    for result_particle, vertex_orders in self.steps(
                        left_particle, right_particle, vertex_allowed
                    ):
                        bucket = added.setdefault(result_particle, set())
                        for left_orders in left_orders_set:
                            for right_orders in right_orders_set:
                                coupling_orders = self.combined(
                                    left_orders, right_orders, vertex_orders
                                )
                                if coupling_orders is not None:
                                    bucket.add(coupling_orders)
            found = self.merges[key] = tuple(
                (particle, frozenset(orders)) for particle, orders in added.items()
            )
        return found

    def _vertex_kept(
        self, vertex: Vertex, vertex_allowed: Callable[[Vertex], bool] | None
    ) -> bool:
        return not (
            vertex.kind in self.ignored_vertex_kinds
            or vertex.particles[2] in self.ignored_particle_ids
            or (vertex_allowed is not None and not vertex_allowed(vertex))
            or self.tables.model.skip_duplicate_vertex_orientation(vertex)
        )

    def steps(
        self,
        left: int,
        right: int,
        vertex_allowed: Callable[[Vertex], bool] | None,
    ) -> tuple[tuple[int, CouplingOrders], ...]:
        """The result particle and coupling orders of each kept vertex taking
        ``left`` and ``right``, in the model's order."""

        found = self._steps.get((left, right))
        if found is None:
            model = self.tables.model
            found = self._steps[(left, right)] = tuple(
                (vertex.particles[2], model.vertex_coupling_orders(vertex))
                for vertex in model.vertices_accepting(
                    left, right, color_accuracy=self.color_accuracy
                )
                if self._vertex_kept(vertex, vertex_allowed)
            )
        return found

    def closings(
        self,
        left: int,
        right: int,
        vertex_allowed: Callable[[Vertex], bool] | None,
    ) -> tuple[bool, tuple[CouplingOrders, ...]]:
        """Whether ``left`` and ``right`` contract directly, and the coupling
        orders of each kept vertex closing them."""

        found = self._closings.get((left, right))
        if found is None:
            model = self.tables.model
            found = self._closings[(left, right)] = (
                model.direct_contraction_possible(left, right),
                tuple(
                    model.vertex_coupling_orders(vertex)
                    for vertex in model.vertices_accepting(
                        left, right, color_accuracy=self.color_accuracy
                    )
                    if self._vertex_kept(vertex, vertex_allowed)
                    and model.closure_contraction_ir(vertex.particles[2]) is not None
                ),
            )
        return found

    def combined(
        self,
        left: CouplingOrders,
        right: CouplingOrders,
        vertex: CouplingOrders,
    ) -> CouplingOrders | None:
        """``_combine_coupling_order_tuples`` of the three, None outside the
        limits."""

        key = (left, right, vertex)
        found = self._combined.get(key, _COMBINE_MISS)
        if found is _COMBINE_MISS:
            total = _combine_coupling_order_tuples(left, right, vertex)
            found = self._combined[key] = (
                total if _coupling_orders_within_limits(total, self.limits) else None
            )
        return found  # type: ignore[return-value]


class ClosureSweepTables:
    """Model lookups of the closure-order sweep, shared by the sweeps of
    several processes over one model: an entry reads the model and its key
    only (a vertex filter shares entries through a key naming every input it
    reads, ``ColorEngine.vertex_allowed_key``)."""

    def __init__(self, model: Model) -> None:
        self.model = model
        self._rights: dict[str, dict[int, tuple[int, ...]]] = {}
        self._closure_rights: dict[str, dict[int, tuple[int, ...]]] = {}
        self._views: dict[tuple[object, ...], _SweepView] = {}
        self._schedules: dict[
            tuple[int, bool, frozenset[int] | None], tuple[_ScheduleEntry, ...]
        ] = {}
        self._structures: dict[tuple[int, frozenset[int] | None], int] = {}
        self._model_values: dict[Callable[[Model], object], object] = {}

    def model_value(self, compute: Callable[[Model], _T]) -> _T:
        """``compute(model)`` once per tables (``compute`` reads the model alone)."""

        if compute not in self._model_values:
            self._model_values[compute] = compute(self.model)
        return self._model_values[compute]  # type: ignore[return-value]

    def right_particles_by_left(
        self, color_accuracy: str
    ) -> dict[int, tuple[int, ...]]:
        found = self._rights.get(color_accuracy)
        if found is None:
            found = self._rights[color_accuracy] = _right_particles_by_left(
                self.model, color_accuracy=color_accuracy
            )
        return found

    def closure_right_particles_by_left(
        self, color_accuracy: str
    ) -> dict[int, tuple[int, ...]]:
        found = self._closure_rights.get(color_accuracy)
        if found is None:
            found = self._closure_rights[color_accuracy] = (
                _closure_right_particles_by_left(
                    self.model, color_accuracy=color_accuracy
                )
            )
        return found

    def view(
        self,
        color_accuracy: str,
        max_coupling_orders: Mapping[str, int],
        ignored_particle_ids: frozenset[int],
        ignored_vertex_kinds: frozenset[int],
        vertex_filter_key: object,
    ) -> _SweepView:
        key = (
            color_accuracy,
            tuple(sorted(max_coupling_orders.items())),
            ignored_particle_ids,
            ignored_vertex_kinds,
            vertex_filter_key,
        )
        found = self._views.get(key)
        if found is None:
            found = self._views[key] = _SweepView(
                self,
                color_accuracy,
                max_coupling_orders,
                ignored_particle_ids,
                ignored_vertex_kinds,
            )
        return found

    def schedule(
        self,
        full_mask: int,
        include_full_mask: bool,
        allowed: frozenset[int] | None,
    ) -> tuple[_ScheduleEntry, ...]:
        """The leg sets of the sweep in order, each with the two sides of its
        ordered splits, restricted to the ``allowed`` leg sets (None: all), a
        number for the leg set with its allowed subsets and its single legs."""

        key = (full_mask, include_full_mask, allowed)
        found = self._schedules.get(key)
        if found is None:
            entries: list[_ScheduleEntry] = []
            for mask in _masks_by_size(full_mask):
                if mask & (mask - 1) == 0 or (
                    mask == full_mask and not include_full_mask
                ):
                    continue
                if allowed is not None and mask not in allowed:
                    continue
                subsets = _nonzero_submasks(mask)
                structure = (
                    mask,
                    None
                    if allowed is None
                    else frozenset(subset for subset in subsets if subset in allowed),
                )
                splits = tuple(
                    (left, right)
                    for left, right in _ordered_splits(mask)
                    if allowed is None or (left in allowed and right in allowed)
                )
                entries.append(
                    (
                        mask,
                        tuple(left for left, _right in splits),
                        tuple(right for _left, right in splits),
                        self._structures.setdefault(structure, len(self._structures)),
                        tuple(
                            subset for subset in subsets if subset & (subset - 1) == 0
                        ),
                    )
                )
            found = self._schedules[key] = tuple(entries)
        return found


def _sweep_view(
    model: Model,
    color_accuracy: str,
    max_coupling_orders: Mapping[str, int],
    ignored_particle_ids: frozenset[int],
    ignored_vertex_kinds: frozenset[int],
    vertex_allowed: Callable[[Vertex], bool] | None,
    tables: ClosureSweepTables | None,
    vertex_filter_key: object,
) -> _SweepView:
    """A shared view of ``tables``, or a private one when there are none or
    the vertex filter has no key."""

    if tables is not None and tables.model is not model:
        raise ValueError("closure sweep tables belong to another model")
    if tables is None or (vertex_allowed is not None and vertex_filter_key is None):
        return ClosureSweepTables(model).view(
            color_accuracy,
            max_coupling_orders,
            ignored_particle_ids,
            ignored_vertex_kinds,
            None,
        )
    return tables.view(
        color_accuracy,
        max_coupling_orders,
        ignored_particle_ids,
        ignored_vertex_kinds,
        None if vertex_allowed is None else ("filter", vertex_filter_key),
    )


def _species_coupling_orders_by_mask(
    process_ir: CanonicalProcessIR,
    model: Model,
    *,
    max_coupling_orders: Mapping[str, int],
    ignored_particle_ids: frozenset[int],
    ignored_vertex_kinds: frozenset[int] = frozenset(),
    vertex_allowed: Callable[[Vertex], bool] | None = None,
    mask_allowed: Callable[[int], bool] | None = None,
    include_full_mask: bool = False,
    tables: ClosureSweepTables | None = None,
    vertex_filter_key: object = None,
) -> dict[int, dict[int, set[CouplingOrders]]]:
    """The forward species and coupling-order sweep: per leg set, the
    particles a current over it can carry, each with its Pareto-minimal
    coupling orders within ``max_coupling_orders``.

    Single legs are the external particles; larger leg sets combine two
    disjoint ones through a model vertex that is not of an
    ``ignored_vertex_kinds`` kind, does not produce an
    ``ignored_particle_ids`` particle and passes ``vertex_allowed`` (the
    colour engine's filter in the DAG compiler). ``mask_allowed`` restricts
    the leg sets and their splits; the full leg set is left to the closure
    unless ``include_full_mask``. A species with no order within the limits
    may be present with an empty order set. ``tables`` shares the model
    lookups and the species maps (read only) between sweeps; with a
    ``vertex_allowed`` only under its ``vertex_filter_key``.
    """

    full_mask = _labels_mask(leg.label for leg in process_ir.legs)
    possible: dict[int, dict[int, set[CouplingOrders]]] = {}
    for leg in process_ir.legs:
        if leg.outgoing_pdg is None:
            continue
        particle_id = int(leg.outgoing_pdg)
        if particle_id in ignored_particle_ids:
            continue
        possible.setdefault(1 << (leg.label - 1), {}).setdefault(
            particle_id,
            set(),
        ).add(())

    view = _sweep_view(
        model,
        process_ir.color_accuracy,
        max_coupling_orders,
        ignored_particle_ids,
        ignored_vertex_kinds,
        vertex_allowed,
        tables,
        vertex_filter_key,
    )
    allowed = (
        None
        if mask_allowed is None
        else frozenset(
            mask for mask in _nonzero_submasks(full_mask) if mask_allowed(mask)
        )
    )
    # A split adds what its two species maps add (``_SweepView.merge``).
    species_ids = {mask: view.species_id(species) for mask, species in possible.items()}
    merges = view.merges
    currents = view.currents
    particle_by_leg = {
        1 << (leg.label - 1): (
            None if leg.outgoing_pdg is None else int(leg.outgoing_pdg)
        )
        for leg in process_ir.legs
    }
    schedule = view.tables.schedule(full_mask, include_full_mask, allowed)
    for mask, lefts, rights, structure, legs in schedule:
        current_key = (structure, tuple([particle_by_leg[leg] for leg in legs]))
        shared = currents.get(current_key)
        if shared is not None:
            shared_species, shared_id = shared
            if shared_species is not None and shared_id is not None:
                possible[mask] = shared_species
                species_ids[mask] = shared_id
            continue
        # The species maps of each split, numbered (None: no current), once
        # each in their first order: a repeated pair adds nothing new.
        species = None
        number = species_ids.get
        pairs = zip(map(number, lefts), map(number, rights), strict=True)
        for left_id, right_id in dict.fromkeys(pairs):
            if left_id is None or right_id is None:
                continue
            added = merges.get((left_id, right_id))
            if added is None:
                added = view.merge(left_id, right_id, vertex_allowed)
            if added:
                if species is None:
                    species = possible.setdefault(mask, {})
                for result_particle, orders in added:
                    species.setdefault(result_particle, set()).update(orders)
        # Pruning once per leg set keeps the minimal orders of all its splits
        # (the splits read only smaller leg sets).
        species = possible.get(mask)
        if species:
            for result_particle, order_bucket in species.items():
                species[result_particle] = (
                    set(order_bucket)
                    if len(order_bucket) < 2
                    else set(_pareto_minimal_coupling_orders(order_bucket))
                )
            species_ids[mask] = view.species_id(species)
        currents[current_key] = (species or None, species_ids.get(mask))
    return possible


def _closure_total_coupling_orders(
    process_ir: CanonicalProcessIR,
    model: Model,
    color_engine: ColorEngine,
    closure_candidate_splits: Iterable[tuple[int, int]],
    closure_reachable_masks: frozenset[int] | None,
    color_order_reachable_masks: frozenset[int] | None,
    *,
    max_coupling_orders: Mapping[str, int],
    ignored_particle_ids: frozenset[int],
    ignored_vertex_kinds: frozenset[int],
    tables: ClosureSweepTables | None = None,
) -> frozenset[CouplingOrders]:
    """Return model-reachable total coupling orders for amplitude closures."""

    vertex_filter_key = color_engine.vertex_allowed_key()
    possible = _species_coupling_orders_by_mask(
        process_ir,
        model,
        max_coupling_orders=max_coupling_orders,
        ignored_particle_ids=ignored_particle_ids,
        ignored_vertex_kinds=ignored_vertex_kinds,
        vertex_allowed=color_engine.vertex_allowed,
        mask_allowed=lambda mask: _mask_allowed_by_reachability(
            mask,
            closure_reachable_masks,
            color_order_reachable_masks,
        ),
        tables=tables,
        vertex_filter_key=vertex_filter_key,
    )

    view = _sweep_view(
        model,
        process_ir.color_accuracy,
        max_coupling_orders,
        ignored_particle_ids,
        ignored_vertex_kinds,
        color_engine.vertex_allowed,
        tables,
        vertex_filter_key,
    )
    closure_right_particles_by_left = view.closure_rights
    combined = view.combined
    totals: set[CouplingOrders] = set()
    for left_mask, right_mask in closure_candidate_splits:
        left_species = possible.get(left_mask)
        right_species = possible.get(right_mask)
        if not left_species or not right_species:
            continue
        for left_particle, left_orders_set in left_species.items():
            for right_particle in closure_right_particles_by_left.get(
                left_particle,
                (),
            ):
                right_orders_set = right_species.get(right_particle)
                if not right_orders_set:
                    continue
                direct, closing_orders = view.closings(
                    left_particle, right_particle, color_engine.vertex_allowed
                )
                for vertex_orders in ((),) * direct + closing_orders:
                    for left_orders in left_orders_set:
                        for right_orders in right_orders_set:
                            total_orders = combined(
                                left_orders, right_orders, vertex_orders
                            )
                            if total_orders is not None:
                                totals.add(total_orders)
    return frozenset(_pareto_minimal_coupling_orders(totals))


def _coupling_order_degree(
    orders: CouplingOrders,
    *,
    hierarchies: Mapping[str, int] | None = None,
) -> int:
    priorities = hierarchies or {}
    return sum(
        int(value) * max(1, int(priorities.get(str(name).upper(), 1)))
        for name, value in orders
    )


def _coupling_order_envelope(orders: Iterable[CouplingOrders]) -> dict[str, int]:
    envelope: dict[str, int] = {}
    for order_tuple in orders:
        for name, value in order_tuple:
            normalized = str(name).upper()
            envelope[normalized] = max(envelope.get(normalized, 0), int(value))
    return envelope


def _pareto_minimal_coupling_orders(
    orders: Iterable[CouplingOrders],
) -> tuple[CouplingOrders, ...]:
    normalized = tuple(sorted(set(orders)))
    minimal: list[CouplingOrders] = []
    for candidate in normalized:
        if any(
            _coupling_orders_dominate(other, candidate)
            for other in normalized
            if other != candidate
        ):
            continue
        minimal.append(candidate)
    return tuple(minimal)


def _coupling_orders_dominate(left: CouplingOrders, right: CouplingOrders) -> bool:
    left_map = dict(left)
    right_map = dict(right)
    keys = set(left_map) | set(right_map)
    return all(left_map.get(key, 0) <= right_map.get(key, 0) for key in keys) and any(
        left_map.get(key, 0) < right_map.get(key, 0) for key in keys
    )


def _mask_allowed_by_reachability(
    mask: int,
    closure_reachable_masks: frozenset[int] | None,
    color_order_reachable_masks: frozenset[int] | None,
) -> bool:
    if closure_reachable_masks is not None and mask not in closure_reachable_masks:
        return False
    return not (
        color_order_reachable_masks is not None
        and mask not in color_order_reachable_masks
    )


def _state_allowed_by_reachability(
    useful_states_by_mask: UsefulStateMap,
    mask: int,
    particle_id: int,
    coupling_orders: CouplingOrders,
) -> bool:
    return coupling_orders in useful_states_by_mask.get(mask, {}).get(
        particle_id,
        (),
    )


def _nonzero_submasks(mask: int) -> tuple[int, ...]:
    submasks: list[int] = []
    submask = mask
    while submask:
        submasks.append(submask)
        submask = (submask - 1) & mask
    return tuple(submasks)


def _masks_by_size(full_mask: int) -> tuple[int, ...]:
    masks = []
    submask = full_mask
    while submask:
        masks.append(submask)
        submask = (submask - 1) & full_mask
    return tuple(sorted(masks, key=lambda value: (value.bit_count(), value)))


def _ordered_splits(mask: int) -> tuple[tuple[int, int], ...]:
    splits: list[tuple[int, int]] = []
    left = (mask - 1) & mask
    while left:
        right = mask ^ left
        if right:
            splits.append((left, right))
        left = (left - 1) & mask
    return tuple(splits)
