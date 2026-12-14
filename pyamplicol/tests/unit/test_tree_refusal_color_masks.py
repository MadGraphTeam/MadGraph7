# SPDX-License-Identifier: 0BSD
"""The LC colour-order masks of the tree-diagram check: the same masks as the
segment-by-segment walk, computed once per colour plan and representation
map of a request, with refusals unchanged."""

from __future__ import annotations

from collections.abc import Iterable

import pytest

import pyamplicol.generation.service as generation_service
from pyamplicol import Generator, ModelSource, NoTreeDiagramError, ProcessSet
from pyamplicol.color.plan import GenericColorPlan, build_color_plan
from pyamplicol.config import Action, EvaluatorConfig, ProcessConfig, RunConfig
from pyamplicol.generation.dag_ordering import (
    _known_color_representation,
    _labels_mask,
    _lc_color_order_reachable_masks,
    _nonzero_submasks,
)
from pyamplicol.models import BuiltinSMModel
from pyamplicol.models.base import Model
from pyamplicol.models.builtin.process_ir import build_process_ir
from pyamplicol.processes.ir import CanonicalProcessIR


def _submasks(labels: Iterable[int]) -> tuple[int, ...]:
    label_tuple = tuple(labels)
    return tuple(
        sum(
            1 << (label - 1)
            for index, label in enumerate(label_tuple)
            if bits & (1 << index)
        )
        for bits in range(1 << len(label_tuple))
    )


def _reference_masks(
    process_ir: CanonicalProcessIR, color_plan: GenericColorPlan, model: Model
) -> frozenset[int] | None:
    """The former walk: every segment of every word of every sector."""

    if not color_plan.sectors:
        return None
    full_mask = _labels_mask(leg.label for leg in process_ir.legs)
    colored: set[int] = set()
    singlets: set[int] = set()
    for leg in process_ir.legs:
        if leg.outgoing_pdg is None:
            return None
        representation = _known_color_representation(model, int(leg.outgoing_pdg))
        if representation is None:
            return None
        (colored if representation != 1 else singlets).add(leg.label)
    if not colored:
        return frozenset(_nonzero_submasks(full_mask))
    allowed: set[int] = set()
    for sector in color_plan.sectors:
        if {label for group in sector.coloured_label_groups for label in group} != (
            colored
        ) or set(sector.singlet_labels) != singlets:
            return None
        allowed.update(mask for mask in _submasks(sector.singlet_labels) if mask)
        for raw_word in sector.admissible_traversal_words:
            word = tuple(label for label in raw_word if label in colored)
            for start in range(len(word)):
                segment = 0
                for stop in range(start, len(word)):
                    segment |= 1 << (word[stop] - 1)
                    allowed.update(
                        segment | mask for mask in _submasks(sector.singlet_labels)
                    )
    allowed.update(1 << (label - 1) for label in colored | singlets)
    return frozenset(mask for mask in allowed if mask & full_mask)


PROCESSES = (
    "g g > g g g",
    "u u~ > d d~ g",
    "u u~ > u u~ g g",
    "u u~ > d d~ s s~",
    "u u~ > e+ e- g",
    "u u~ > z g g",
    "g g > z z",
    "e+ e- > mu+ mu-",
)


@pytest.mark.parametrize("accuracy", ("lc", "full"))
@pytest.mark.parametrize("process", PROCESSES)
def test_masks_match_the_segment_walk(process: str, accuracy: str) -> None:
    model = BuiltinSMModel()
    process_ir = build_process_ir(process, color_accuracy=accuracy)
    plan = build_color_plan(process_ir, color_accuracy=accuracy)

    assert _lc_color_order_reachable_masks(process_ir, plan, model) == _reference_masks(
        process_ir, plan, model
    )


def _plan(processes: tuple[str, ...]) -> tuple[str, ...]:
    plan = Generator(
        RunConfig(
            action=Action.GENERATE,
            process=ProcessConfig(
                multiparticles={"j": ("d", "u", "s", "d~", "u~", "s~", "g")}
            ),
            evaluator=EvaluatorConfig(execution_mode="compiled"),
        )
    ).plan(ProcessSet.from_expressions(processes), model=ModelSource.built_in_sm())
    return tuple(process.expression for process in plan.concrete_processes)


def test_masks_once_per_colour_plan_and_refusal_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    keys: list[tuple[object, ...]] = []
    members: list[CanonicalProcessIR] = []
    compute = generation_service._lc_color_order_reachable_masks
    refuse = generation_service.GenerationBackend._refuse_requests_without_tree_diagrams

    def counted(
        process: CanonicalProcessIR, plan: GenericColorPlan, model: Model
    ) -> frozenset[int] | None:
        keys.append(
            (
                plan.sectors,
                tuple(
                    (leg.label, _known_color_representation(model, leg.outgoing_pdg))
                    for leg in process.legs
                ),
            )
        )
        result = compute(process, plan, model)
        assert result == _reference_masks(process, plan, model)
        return result

    def captured(self, expanded, model, *args, **kwargs):  # type: ignore[no-untyped-def]
        members.extend(entry.process_ir for entry in expanded)
        return refuse(self, expanded, model, *args, **kwargs)

    monkeypatch.setattr(generation_service, "_lc_color_order_reachable_masks", counted)
    monkeypatch.setattr(
        generation_service.GenerationBackend,
        "_refuse_requests_without_tree_diagrams",
        captured,
    )

    served = _plan(("j j > j j j",))

    # One evaluation per colour plan and representation map, not per member.
    assert 0 < len(keys) == len(set(keys)) < len(members)
    assert served

    keys.clear()
    with pytest.raises(NoTreeDiagramError) as caught:
        _plan(("j j > j j j", "a a > a a"))
    assert caught.value.processes == ("a a > a a",)
    assert str(caught.value).startswith("no tree-level diagram: process 'a a > a a'")
