# SPDX-License-Identifier: 0BSD
"""The caches of the closure-order sweep give exactly the uncached answers:
the sweep tables shared between processes, coupling-order limits and colour
accuracies; colour plans shared by members with equal plan inputs; the
memoised canonical closure word; and the tree-diagram refusal check, member
by member."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any

import pytest

import pyamplicol.generation.service as generation_service
from pyamplicol import Generator, ModelSource, NoTreeDiagramError, ProcessSet
from pyamplicol.api.errors import RequestFilterError
from pyamplicol.color.plan import GenericColorPlan, build_color_plan
from pyamplicol.color.plan_build import color_plan_inputs
from pyamplicol.config import Action, EvaluatorConfig, ProcessConfig, RunConfig
from pyamplicol.generation.dag_algorithms import (
    _closure_totals_from_color_plan,
    has_model_supported_amplitudes,
)
from pyamplicol.generation.dag_color import ColorEngine
from pyamplicol.generation.dag_ordering import (
    _closure_candidate_splits,
    _closure_side_reachable_masks,
    _labels_mask,
    _lc_color_order_reachable_masks,
)
from pyamplicol.generation.dag_reachability import (
    ClosureSweepTables,
    _closure_right_particles_by_left,
    _combine_coupling_order_tuples,
    _coupling_orders_within_limits,
    _mask_allowed_by_reachability,
    _masks_by_size,
    _normalize_coupling_order_limits,
    _ordered_splits,
    _pareto_minimal_coupling_orders,
    _right_particles_by_left,
    _species_coupling_orders_by_mask,
)
from pyamplicol.models import BuiltinSMModel
from pyamplicol.models.base import CouplingOrders, Model, Vertex
from pyamplicol.models.builtin.process_ir import build_process_ir
from pyamplicol.processes.ir import CanonicalProcessIR

PROCESSES = (
    "g g > g g g",
    "u u~ > d d~ g",
    "u u~ > u u~ g g",
    "d d~ > u u~ s s~",
    "u u~ > e+ e- g",
    "u u~ > z g g",
    "u d~ > w+ g g",
    "g g > z z",
    "e+ e- > mu+ mu- g",
)
LIMITS: tuple[Mapping[str, int] | None, ...] = (
    None,
    {"QED": 0},
    {"QCD": 2},
    {"QCD": 1, "QED": 2},
    {"QED": 1},
)


def _reference_species(
    process_ir: CanonicalProcessIR,
    model: Model,
    *,
    max_coupling_orders: Mapping[str, int],
    vertex_allowed: Callable[[Vertex], bool] | None = None,
    mask_allowed: Callable[[int], bool] | None = None,
    include_full_mask: bool = False,
) -> dict[int, dict[int, set[CouplingOrders]]]:
    """The former sweep: every split of every leg set, pruned per vertex."""

    full_mask = _labels_mask(leg.label for leg in process_ir.legs)
    possible: dict[int, dict[int, set[CouplingOrders]]] = {}
    for leg in process_ir.legs:
        if leg.outgoing_pdg is not None:
            possible.setdefault(1 << (leg.label - 1), {}).setdefault(
                int(leg.outgoing_pdg), set()
            ).add(())
    accuracy = process_ir.color_accuracy
    rights = _right_particles_by_left(model, color_accuracy=accuracy)
    for mask in _masks_by_size(full_mask):
        if mask & (mask - 1) == 0 or (mask == full_mask and not include_full_mask):
            continue
        if mask_allowed is not None and not mask_allowed(mask):
            continue
        for left_mask, right_mask in _ordered_splits(mask):
            if mask_allowed is not None and not (
                mask_allowed(left_mask) and mask_allowed(right_mask)
            ):
                continue
            left_species = possible.get(left_mask)
            right_species = possible.get(right_mask)
            if not left_species or not right_species:
                continue
            for left, left_orders_set in tuple(left_species.items()):
                for right in rights.get(left, ()):
                    right_orders_set = right_species.get(right)
                    if not right_orders_set:
                        continue
                    for vertex in model.vertices_accepting(
                        left, right, color_accuracy=accuracy
                    ):
                        if (
                            vertex_allowed is not None and not vertex_allowed(vertex)
                        ) or model.skip_duplicate_vertex_orientation(vertex):
                            continue
                        result = vertex.particles[2]
                        bucket = possible.setdefault(mask, {}).setdefault(result, set())
                        for left_orders in tuple(left_orders_set):
                            for right_orders in tuple(right_orders_set):
                                orders = _combine_coupling_order_tuples(
                                    left_orders,
                                    right_orders,
                                    model.vertex_coupling_orders(vertex),
                                )
                                if _coupling_orders_within_limits(
                                    orders, max_coupling_orders
                                ):
                                    bucket.add(orders)
                        possible[mask][result] = set(
                            _pareto_minimal_coupling_orders(bucket)
                        )
    return possible


def _reference_totals(
    process_ir: CanonicalProcessIR,
    model: Model,
    plan: GenericColorPlan,
    max_coupling_orders: Mapping[str, int] | None,
) -> frozenset[CouplingOrders]:
    limits = _normalize_coupling_order_limits(max_coupling_orders)
    engine = ColorEngine(plan, model)
    full_mask = _labels_mask(leg.label for leg in process_ir.legs)
    splits = _closure_candidate_splits(process_ir, model, engine)
    closure_masks = _closure_side_reachable_masks(full_mask, splits)
    order_masks = _lc_color_order_reachable_masks(process_ir, plan, model)
    possible = _reference_species(
        process_ir,
        model,
        max_coupling_orders=limits,
        vertex_allowed=engine.vertex_allowed,
        mask_allowed=lambda mask: _mask_allowed_by_reachability(
            mask, closure_masks, order_masks
        ),
    )
    closure_rights = _closure_right_particles_by_left(
        model, color_accuracy=process_ir.color_accuracy
    )
    totals: set[CouplingOrders] = set()
    for left_mask, right_mask in splits:
        right_species = possible.get(right_mask, {})
        for left, left_orders_set in possible.get(left_mask, {}).items():
            for right in closure_rights.get(left, ()):
                right_orders_set = right_species.get(right)
                if not right_orders_set:
                    continue
                vertex_orders: list[CouplingOrders] = (
                    [()] if model.direct_contraction_possible(left, right) else []
                )
                vertex_orders.extend(
                    model.vertex_coupling_orders(vertex)
                    for vertex in model.vertices_accepting(
                        left, right, color_accuracy=process_ir.color_accuracy
                    )
                    if engine.vertex_allowed(vertex)
                    and not model.skip_duplicate_vertex_orientation(vertex)
                    and model.closure_contraction_ir(vertex.particles[2]) is not None
                )
                for orders in vertex_orders:
                    for left_orders in left_orders_set:
                        for right_orders in right_orders_set:
                            total = _combine_coupling_order_tuples(
                                left_orders, right_orders, orders
                            )
                            if _coupling_orders_within_limits(total, limits):
                                totals.add(total)
    return frozenset(_pareto_minimal_coupling_orders(totals))


@pytest.fixture(scope="module")
def model() -> BuiltinSMModel:
    return BuiltinSMModel()


def test_shared_tables_give_the_former_totals(model: BuiltinSMModel) -> None:
    # One table for every process, limit and accuracy: its views and shared
    # leg-set currents must never leak between them.
    tables = ClosureSweepTables(model)
    supported = unsupported = 0
    for _ in range(2):
        for accuracy in ("lc", "full"):
            for process in PROCESSES:
                process_ir = build_process_ir(process, color_accuracy=accuracy)
                plan = build_color_plan(process_ir, color_accuracy=accuracy)
                for limits in LIMITS:
                    expected = _reference_totals(process_ir, model, plan, limits)
                    for sweep_tables in (None, tables):
                        totals = _closure_totals_from_color_plan(
                            process_ir,
                            model=model,
                            color_plan=plan,
                            max_coupling_orders=limits,
                            sweep_tables=sweep_tables,
                        )
                        assert frozenset(totals) == expected, (process, limits)
                        assert tuple(totals) == tuple(expected)
                        assert has_model_supported_amplitudes(
                            process_ir,
                            model=model,
                            color_plan=plan,
                            max_coupling_orders=limits,
                            sweep_tables=sweep_tables,
                        ) == bool(expected)
                    supported += bool(expected)
                    unsupported += not expected
    # The set mixes processes with and without closures within the limits.
    assert supported and unsupported


@pytest.mark.parametrize("process", PROCESSES)
def test_unrestricted_sweep_matches_the_former_sweep(
    model: BuiltinSMModel, process: str
) -> None:
    process_ir = build_process_ir(process, color_accuracy="full")
    limits = {"QED": 2}
    expected = _reference_species(
        process_ir, model, max_coupling_orders=limits, include_full_mask=True
    )
    swept = _species_coupling_orders_by_mask(
        process_ir,
        model,
        max_coupling_orders=limits,
        ignored_particle_ids=frozenset(),
        include_full_mask=True,
    )
    # The same leg sets, species and orders, in the same order.
    assert list(swept) == list(expected)
    assert {mask: list(species) for mask, species in swept.items()} == {
        mask: list(species) for mask, species in expected.items()
    }
    assert swept == expected


def test_plans_with_equal_inputs_differ_in_their_process_alone() -> None:
    processes = ("u u~ > d d~ g g", "u u~ > s s~ g g", "d d~ > c c~ g g")
    for accuracy in ("lc", "full"):
        built = [
            (process_ir, build_color_plan(process_ir, color_accuracy=accuracy))
            for process_ir in (
                build_process_ir(process, color_accuracy=accuracy)
                for process in processes
            )
        ]
        keys = {
            color_plan_inputs(process_ir, color_accuracy=accuracy)
            for process_ir, _ in built
        }
        assert len(keys) == 1
        first = built[0][1]
        for process_ir, plan in built:
            assert replace(first, process=process_ir) == plan


def test_canonical_closure_word_is_memoised_per_label_order() -> None:
    process_ir = build_process_ir("u u~ > d d~ g g", color_accuracy="full")
    reordered = replace(process_ir, legs=tuple(reversed(process_ir.legs)))
    plan = build_color_plan(process_ir, color_accuracy="full")
    fresh = build_color_plan(process_ir, color_accuracy="full")
    for sector, fresh_sector in zip(plan.sectors, fresh.sectors, strict=True):
        for process in (process_ir, reordered, process_ir, reordered):
            # The unmemoised blocks of an equal sector, read afresh each time.
            expected = tuple(
                label
                for block in fresh_sector._canonical_closure_blocks(process)
                for label in block
            )
            assert sector.canonical_closure_traversal_word(process) == expected
    assert any(
        sector.canonical_closure_traversal_word(process_ir)
        != sector.canonical_closure_traversal_word(reordered)
        for sector in plan.sectors
    )


def _plan(processes: tuple[str, ...], **settings: object) -> tuple[str, ...]:
    plan = Generator(
        RunConfig(
            action=Action.GENERATE,
            process=ProcessConfig(
                multiparticles={
                    "j": ("d", "u", "s", "c", "d~", "u~", "s~", "c~", "g"),
                },
                **settings,  # type: ignore[arg-type]
            ),
            evaluator=EvaluatorConfig(execution_mode="compiled"),
        )
    ).plan(ProcessSet.from_expressions(processes), model=ModelSource.built_in_sm())
    return tuple(process.expression for process in plan.concrete_processes)


@pytest.mark.parametrize(
    ("settings", "some_without"),
    (
        ({}, False),
        ({"max_coupling_orders": {"QED": 0}}, True),
        (
            {"coupling_order_policy": "explicit", "max_coupling_orders": {"QCD": 0}},
            True,
        ),
    ),
)
def test_refusal_check_answers_each_member_as_uncached(
    monkeypatch: pytest.MonkeyPatch, settings: dict[str, object], some_without: bool
) -> None:
    answers: list[bool] = []
    check = generation_service.has_model_supported_amplitudes

    def compared(process: CanonicalProcessIR, **kwargs: Any) -> bool:
        answer = check(process, **kwargs)
        model = kwargs["model"]
        plan = build_color_plan(
            process,
            color_accuracy=process.color_accuracy,
            fold_trace_reflections=model.lc_trace_reflection_equivalence_is_proven(
                process
            ),
        )
        uncached = has_model_supported_amplitudes(
            process,
            model=model,
            color_plan=plan,
            max_coupling_orders=kwargs["max_coupling_orders"],
        )
        assert answer == uncached, process.process
        answers.append(answer)
        return answer

    monkeypatch.setattr(generation_service, "has_model_supported_amplitudes", compared)
    # Refused or not, every member is answered as the uncached check does.
    with contextlib.suppress(NoTreeDiagramError, RequestFilterError):
        _plan(("j j > j j", "j j > j a"), **settings)
    assert True in answers
    assert (False in answers) == some_without
