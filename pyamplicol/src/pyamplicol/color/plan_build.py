# SPDX-License-Identifier: 0BSD
"""Construction of color sectors from canonical process data."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import replace
from itertools import permutations, product

from ..config.errors import ConfigurationError
from ..processes.ir import CanonicalProcessIR, ProcessLegIR
from .plan_types import (
    GenericColorPlan,
    LCColorSector,
    LCOpenColorLine,
)


def build_color_plan(
    process: CanonicalProcessIR,
    *,
    color_accuracy: str = "lc",
    max_sectors: int | None = None,
    reference_color_order: Sequence[int] | None = None,
    fold_trace_reflections: bool = False,
    basis: str = "trace",
    line_trace_partitions: Sequence[Sequence[Sequence[int]]] = (),
) -> GenericColorPlan:
    """``line_trace_partitions``: groupings of external gluons into closed
    traces that the process's trees need beside its open lines (a colour
    singlet exchanged between those gluons and the quark lines,
    ``generation.singlet_exchange``); each adds ``"lines-and-traces"``
    sectors after the open-line ones. Empty for every other process, whose
    plan is unchanged.

    ``reference_color_order`` relabels the trace-basis plan, nothing more:
    the sector whose colour tensor the order spells (any cyclic rotation of
    a trace, and its reflection where reflections are folded, is that same
    sector) comes first, the others keep their order, and the set of
    sectors is the plan's without a reference. ``max_sectors`` applies after
    it, so a cap keeps the reference sector."""

    if not isinstance(process, CanonicalProcessIR):
        raise TypeError("color planning requires a model-resolved CanonicalProcessIR")
    if reference_color_order is None or basis != "trace":
        return _build_color_plan(
            process,
            color_accuracy=color_accuracy,
            max_sectors=max_sectors,
            reference_color_order=reference_color_order,
            fold_trace_reflections=fold_trace_reflections,
            basis=basis,
            line_trace_partitions=line_trace_partitions,
        )

    def canonical(cap: int | None) -> GenericColorPlan:
        return _build_color_plan(
            process,
            color_accuracy=color_accuracy,
            max_sectors=cap,
            reference_color_order=None,
            fold_trace_reflections=fold_trace_reflections,
            basis=basis,
            line_trace_partitions=line_trace_partitions,
        )

    plan = canonical(max_sectors)
    named = _reference_lc_color_sectors(process, reference_color_order)
    if not named or not plan.sectors:
        return plan
    word = tuple(int(label) for label in reference_color_order)
    index = _reference_sector_index(plan, named[0], word)
    complete = plan
    if index is None and plan.truncated:
        complete = canonical(None)
        index = _reference_sector_index(complete, named[0], word)
    if index is None:
        return plan
    sectors = complete.sectors
    ordered = (sectors[index], *sectors[:index], *sectors[index + 1 :])
    cap = _normalize_sector_cap(max_sectors)
    kept = ordered if cap is None else ordered[:cap]
    renumbered = tuple(
        replace(sector, id=position) for position, sector in enumerate(kept)
    )
    if complete is plan:
        return replace(plan, sectors=renumbered)
    return replace(
        plan,
        sectors=renumbered,
        truncated=len(ordered) > len(kept),
    )


def color_plan_inputs(
    process: CanonicalProcessIR,
    *,
    color_accuracy: str = "lc",
    fold_trace_reflections: bool = False,
) -> tuple[object, ...]:
    """Everything ``build_color_plan`` reads without a reference order, a cap,
    line-trace partitions or the adjoint basis: two such plans with equal
    inputs differ in their ``process`` alone."""

    if not isinstance(process, CanonicalProcessIR):
        raise TypeError("color planning requires a model-resolved CanonicalProcessIR")
    return (
        color_accuracy,
        process.color_accuracy,
        process.fundamental_labels,
        process.antifundamental_labels,
        process.adjoint_labels,
        process.singlet_labels,
        fold_trace_reflections,
    )


def _reference_sector_index(
    plan: GenericColorPlan, named: LCColorSector, word: tuple[int, ...]
) -> int | None:
    """The position of the plan's sector with the colour tensor of ``named``
    (a reference's spelling), preferring the one spelled ``word``."""

    folded = plan.trace_reflections_folded
    key = _sector_tensor_key(named, folded=folded)
    matches = [
        position
        for position, sector in enumerate(plan.sectors)
        if _sector_tensor_key(sector, folded=folded) == key
    ]
    if not matches:
        return None
    coloured = set(key_labels for key_labels in word)
    for position in matches:
        sector = plan.sectors[position]
        spelled = tuple(
            label
            for label in (sector.word_labels or sector.trace_labels)
            if label in coloured
        )
        if spelled == tuple(label for label in word if label in spelled):
            return position
    return matches[0]


def _canonical_cycle(labels: Sequence[int], *, folded: bool) -> tuple[int, ...]:
    """A trace's labels from its smallest one; with folded reflections the
    smaller of the two orientations."""

    word = tuple(int(label) for label in labels)
    if not word:
        return word
    start = word.index(min(word))
    rotated = word[start:] + word[:start]
    if not folded or len(rotated) < 3:
        return rotated
    return min(rotated, (rotated[0], *reversed(rotated[1:])))


def _sector_tensor_key(sector: LCColorSector, *, folded: bool) -> tuple[object, ...]:
    """The colour tensor a sector stands for: its open lines (fundamental,
    ordered adjoints, antifundamental) as a set, its single trace or closed
    traces as cycles (reflections identified where folded), its singlets."""

    lines = frozenset(
        (
            int(line.fundamental_label),
            tuple(int(label) for label in line.adjoint_labels),
            int(line.antifundamental_label),
        )
        for line in sector.open_color_lines
    )
    traces: tuple[tuple[int, ...], ...]
    if sector.kind == "single-trace":
        traces = (_canonical_cycle(sector.trace_labels, folded=folded),)
    else:
        traces = tuple(
            sorted(
                _canonical_cycle(trace, folded=False)
                for trace in getattr(sector, "closed_traces", ())
            )
        )
    return (sector.kind, lines, traces, tuple(sorted(sector.singlet_labels)))


def _build_color_plan(
    process: CanonicalProcessIR,
    *,
    color_accuracy: str,
    max_sectors: int | None,
    reference_color_order: Sequence[int] | None,
    fold_trace_reflections: bool,
    basis: str,
    line_trace_partitions: Sequence[Sequence[Sequence[int]]],
) -> GenericColorPlan:
    if not isinstance(process, CanonicalProcessIR):
        raise TypeError("color planning requires a model-resolved CanonicalProcessIR")
    process_ir = process
    max_sector_count = _normalize_sector_cap(max_sectors)
    if color_accuracy != process_ir.color_accuracy:
        raise ValueError("color plan accuracy must match the model-resolved process IR")
    if basis not in {"trace", "adjoint"}:
        raise ValueError(f"unknown colour basis {basis!r}")
    if basis == "adjoint":
        return _build_adjoint_color_plan(
            process_ir,
            max_sectors=max_sector_count,
            reference_color_order=reference_color_order,
        )
    fundamental_legs = _legs_by_labels(
        process_ir,
        process_ir.fundamental_labels,
    )
    antifundamental_legs = _legs_by_labels(
        process_ir,
        process_ir.antifundamental_labels,
    )
    adjoint_labels = process_ir.adjoint_labels
    singlet_labels = process_ir.singlet_labels
    if len(fundamental_legs) != len(antifundamental_legs):
        return GenericColorPlan(
            process=process_ir,
            color_accuracy=color_accuracy,
            sectors=(),
            diagnostics=(
                "leading-colour open-line plan requires balanced outgoing "
                "fundamental and antifundamental counts",
            ),
        )
    if not fundamental_legs:
        plan = _build_no_fundamental_color_plan(
            process_ir,
            adjoint_labels=adjoint_labels,
            singlet_labels=singlet_labels,
            max_sectors=max_sector_count,
            reference_color_order=reference_color_order,
            fold_trace_reflections=fold_trace_reflections,
        )
        if not line_trace_partitions or plan.truncated or not plan.sectors:
            return plan
        # Two or more closed traces without an open line (a colour singlet
        # exchanged between two gluon groups): "lines-and-traces" sectors
        # with no open line, after the single-trace ones, under the same cap.
        traced, truncated = _capped_line_trace_sectors(
            _line_trace_sectors(
                (),
                (),
                adjoint_labels,
                singlet_labels,
                line_trace_partitions,
                first_id=len(plan.sectors),
                color_accuracy=color_accuracy,
            ),
            existing=len(plan.sectors),
            max_sectors=max_sector_count,
        )
        if not truncated:
            return replace(plan, sectors=(*plan.sectors, *traced))
        return replace(
            plan,
            sectors=(*plan.sectors, *traced),
            truncated=True,
            diagnostics=(
                *plan.diagnostics,
                "leading-colour trace enumeration reached "
                f"max_sectors={max_sector_count}",
            ),
        )

    sectors: list[LCColorSector] = list(
        _reference_lc_color_sectors(process_ir, reference_color_order)
    )
    seen_sector_keys = {_sector_dedup_key(sector) for sector in sectors}
    truncated = False
    for antifundamental_permutation in permutations(antifundamental_legs):
        for adjoint_allocation in _iter_ordered_adjoint_allocations(
            adjoint_labels,
            len(fundamental_legs),
        ):
            lines = tuple(
                LCOpenColorLine(
                    fundamental_label=fundamental.label,
                    antifundamental_label=antifundamental.label,
                    adjoint_labels=tuple(adjoint_allocation[index]),
                )
                for index, (fundamental, antifundamental) in enumerate(
                    zip(
                        fundamental_legs,
                        antifundamental_permutation,
                        strict=True,
                    )
                )
            )
            for word_labels in _iter_open_line_color_words(
                lines,
                include_block_permutations=color_accuracy != "lc",
            ):
                candidate = LCColorSector(
                    id=len(sectors),
                    kind="open-lines",
                    open_color_lines=lines,
                    singlet_labels=singlet_labels,
                    word_labels=word_labels,
                )
                key = _sector_dedup_key(candidate)
                if key in seen_sector_keys:
                    continue
                # A cap truncates the plan only when it leaves a sector out.
                if max_sector_count is not None and len(sectors) >= max_sector_count:
                    truncated = True
                    break
                seen_sector_keys.add(key)
                sectors.append(candidate)
            if truncated:
                break
        if truncated:
            break

    if line_trace_partitions and not truncated:
        # The lines-and-traces sectors follow the open-line sectors in the one
        # ordered list that max_sectors caps.
        traced, truncated = _capped_line_trace_sectors(
            _line_trace_sectors(
                fundamental_legs,
                antifundamental_legs,
                adjoint_labels,
                singlet_labels,
                line_trace_partitions,
                first_id=len(sectors),
                color_accuracy=color_accuracy,
            ),
            existing=len(sectors),
            max_sectors=max_sector_count,
        )
        sectors.extend(traced)
    diagnostics: tuple[str, ...] = ()
    if truncated:
        diagnostics = (
            f"leading-colour sector enumeration reached max_sectors={max_sector_count}",
        )
    return GenericColorPlan(
        process=process_ir,
        color_accuracy=color_accuracy,
        sectors=tuple(sectors),
        diagnostics=diagnostics,
        truncated=truncated,
    )


def _capped_line_trace_sectors(
    sectors: Sequence[LCColorSector],
    *,
    existing: int,
    max_sectors: int | None,
) -> tuple[tuple[LCColorSector, ...], bool]:
    """The lines-and-traces sectors that fit under ``max_sectors`` after
    ``existing`` sectors, and whether the cap left one out (the list is
    complete here, so a cap equal to the count truncates nothing)."""

    sectors = tuple(sectors)
    # The list is known here: a cap that leaves none out truncates nothing.
    if max_sectors is None or not sectors or existing + len(sectors) <= max_sectors:
        return sectors, False
    return sectors[: max(max_sectors - existing, 0)], True


def _normalize_sector_cap(value: int | None) -> int | None:
    if value is None:
        return None
    normalized = int(value)
    return None if normalized < 0 else normalized


def _build_adjoint_color_plan(
    process: CanonicalProcessIR,
    *,
    max_sectors: int | None,
    reference_color_order: Sequence[int] | None,
) -> GenericColorPlan:
    """Choose two-anchor primitive words for the DDM half-ladder metric.

    The generation service additionally proves connected f-tree colour for
    the selected model interactions and coupling orders. These records retain
    their single-trace *ordering* shape, leaving the ordered-current grammar intact.
    """

    labels = tuple(sorted(process.adjoint_labels))
    if (
        len(labels) < 2
        or len(labels) + len(process.singlet_labels) != len(process.legs)
        or process.fundamental_labels
        or process.antifundamental_labels
    ):
        raise ValueError(
            "DDM colour basis requires external adjoints and optional singlets"
        )
    if process.color_accuracy not in {"nlc", "full"}:
        raise ValueError("adjoint colour basis requires NLC or full colour")
    first, last = labels[0], labels[-1]
    reference = (
        ()
        if reference_color_order is None
        else tuple(int(label) for label in reference_color_order)
    )
    if reference:
        if len(reference) != len(labels) or set(reference) != set(labels):
            raise ValueError("adjoint reference colour order must cover every gluon")
        pivot = reference.index(first)
        reference = reference[pivot:] + reference[:pivot]
        if reference[-1] != last:
            raise ValueError(
                "adjoint reference colour order must preserve both anchors"
            )
    sectors: list[LCColorSector] = []
    if reference and (max_sectors is None or max_sectors > 0):
        sectors.append(
            LCColorSector(
                id=0,
                kind="single-trace",
                trace_labels=reference,
                singlet_labels=process.singlet_labels,
            )
        )
    truncated = False
    for middle in permutations(labels[1:-1]):
        word = (first, *middle, last)
        if sectors and word == reference:
            continue
        if max_sectors is not None and len(sectors) >= max_sectors:
            truncated = True
            break
        sectors.append(
            LCColorSector(
                id=len(sectors),
                kind="single-trace",
                trace_labels=word,
                singlet_labels=process.singlet_labels,
            )
        )
    return GenericColorPlan(
        process=process,
        color_accuracy=process.color_accuracy,
        sectors=tuple(sectors),
        basis="adjoint",
        truncated=truncated,
        diagnostics=(
            (f"adjoint sector enumeration reached max_sectors={max_sectors}",)
            if truncated
            else ()
        ),
    )


def _build_no_fundamental_color_plan(
    process: CanonicalProcessIR,
    *,
    adjoint_labels: tuple[int, ...],
    singlet_labels: tuple[int, ...],
    max_sectors: int | None,
    reference_color_order: Sequence[int] | None = None,
    fold_trace_reflections: bool = False,
) -> GenericColorPlan:
    if not adjoint_labels:
        return GenericColorPlan(
            process=process,
            color_accuracy=process.color_accuracy,
            sectors=(
                LCColorSector(
                    id=0,
                    kind="singlet",
                    singlet_labels=singlet_labels,
                ),
            ),
        )

    first = min(adjoint_labels)
    rest = tuple(label for label in adjoint_labels if label != first)
    sectors: list[LCColorSector] = list(
        _reference_lc_color_sectors(process, reference_color_order)
    )
    seen_sector_keys = {_sector_dedup_key(sector) for sector in sectors}
    truncated = False
    fold_reflections = process.color_accuracy == "lc" and fold_trace_reflections
    seen_reversal_classes: set[tuple[int, ...]] = set()
    for ordered_rest in permutations(rest):
        if fold_reflections:
            canonical = min(ordered_rest, tuple(reversed(ordered_rest)))
            if canonical in seen_reversal_classes:
                continue
            seen_reversal_classes.add(canonical)
        candidate = LCColorSector(
            id=len(sectors),
            kind="single-trace",
            trace_labels=(first, *ordered_rest),
            singlet_labels=singlet_labels,
        )
        key = _sector_dedup_key(candidate)
        if key in seen_sector_keys:
            continue
        # A cap truncates the plan only when it leaves a sector out.
        if max_sectors is not None and len(sectors) >= max_sectors:
            truncated = True
            break
        seen_sector_keys.add(key)
        sectors.append(candidate)
    diagnostics: tuple[str, ...] = ()
    if truncated:
        diagnostics = (
            f"leading-colour trace enumeration reached max_sectors={max_sectors}",
        )
    return GenericColorPlan(
        process=process,
        color_accuracy=process.color_accuracy,
        sectors=tuple(sectors),
        diagnostics=diagnostics,
        truncated=truncated,
        trace_reflections_folded=fold_reflections,
    )


def _legs_by_labels(
    process: CanonicalProcessIR,
    labels: tuple[int, ...],
) -> tuple[ProcessLegIR, ...]:
    by_label = {leg.label: leg for leg in process.legs}
    return tuple(by_label[label] for label in labels)


def validate_reference_color_order(
    process: CanonicalProcessIR,
    reference_color_order: Sequence[int] | None,
) -> None:
    """Refuse a malformed ``process.reference_color_order`` before any work.

    A reference is an ordering of the process's coloured legs: each coloured
    leg exactly once. Colourless legs of the process may stand anywhere in it
    (each at most once) and are ignored, as the shipped examples write them.
    A repeated label, a label the process does not have, or a missing
    coloured leg is a configuration error. A well-formed ordering that spells
    no colour sector (a quark line interrupted by another leg) keeps its
    meaning: it reorders nothing. A process without coloured legs has nothing
    to name: only colourless labels are well formed there, and order nothing.
    """

    if not reference_color_order:
        return
    reference = tuple(int(label) for label in reference_color_order)
    labels = [int(leg.label) for leg in process.legs]
    coloured = {
        *process.fundamental_labels,
        *process.antifundamental_labels,
        *process.adjoint_labels,
    }
    problems: list[str] = []
    repeated = sorted({label for label in reference if reference.count(label) > 1})
    if repeated:
        problems.append(f"repeats the labels {repeated}")
    if foreign := sorted(set(reference) - set(labels)):
        problems.append(f"names labels {foreign} the process does not have")
    if missing := sorted(coloured - set(reference)):
        problems.append(f"leaves out the coloured legs {missing}")
    if problems:
        raise ConfigurationError(
            f"process.reference_color_order={list(reference)} is not an ordering "
            f"of the coloured legs {sorted(coloured)} of {process.process!r} "
            f"(legs {labels}): it " + " and ".join(problems)
        )


def _reference_lc_color_sectors(
    process: CanonicalProcessIR,
    reference_color_order: Sequence[int] | None,
) -> tuple[LCColorSector, ...]:
    if reference_color_order is None:
        return ()
    reference = tuple(int(label) for label in reference_color_order)
    if not reference:
        return ()
    by_label = {leg.label: leg for leg in process.legs}
    coloured_labels = {
        *process.fundamental_labels,
        *process.antifundamental_labels,
        *process.adjoint_labels,
    }
    coloured_word = tuple(label for label in reference if label in coloured_labels)
    if not coloured_word or sorted(coloured_word) != sorted(coloured_labels):
        # A colourless process has no sector to name.
        return ()
    if not process.fundamental_labels:
        if (
            tuple(label for label in coloured_word if label in process.adjoint_labels)
            != coloured_word
        ):
            return ()
        return (
            LCColorSector(
                id=0,
                kind="single-trace",
                trace_labels=coloured_word,
                singlet_labels=process.singlet_labels,
            ),
        )
    lines = _reference_open_lines(process, coloured_word, by_label)
    if lines is None:
        return ()
    word_labels = tuple(label for line in lines for label in line.coloured_labels)
    return (
        LCColorSector(
            id=0,
            kind="open-lines",
            open_color_lines=lines,
            singlet_labels=process.singlet_labels,
            word_labels=word_labels,
        ),
    )


def _reference_open_lines(
    process: CanonicalProcessIR,
    coloured_word: tuple[int, ...],
    by_label: dict[int, ProcessLegIR],
) -> tuple[LCOpenColorLine, ...] | None:
    fundamental_labels = set(process.fundamental_labels)
    antifundamental_labels = set(process.antifundamental_labels)
    adjoint_labels = set(process.adjoint_labels)
    lines: list[LCOpenColorLine] = []
    offset = 0
    while offset < len(coloured_word):
        start = coloured_word[offset]
        if start in fundamental_labels:
            end_labels = antifundamental_labels
            start_is_fundamental = True
        elif start in antifundamental_labels:
            end_labels = fundamental_labels
            start_is_fundamental = False
        else:
            return None
        end = offset + 1
        while end < len(coloured_word) and coloured_word[end] in adjoint_labels:
            end += 1
        if end >= len(coloured_word) or coloured_word[end] not in end_labels:
            return None
        middle = coloured_word[offset + 1 : end]
        if any(label not in adjoint_labels for label in middle):
            return None
        stop = coloured_word[end]
        if start_is_fundamental:
            fundamental_label = start
            antifundamental_label = stop
        else:
            # The same line read from its antiquark end: its gluons in the
            # reverse order.
            fundamental_label = stop
            antifundamental_label = start
            middle = tuple(reversed(middle))
        if by_label[fundamental_label].color_role != "fundamental":
            return None
        if by_label[antifundamental_label].color_role != "antifundamental":
            return None
        lines.append(
            LCOpenColorLine(
                fundamental_label=fundamental_label,
                antifundamental_label=antifundamental_label,
                adjoint_labels=middle,
            )
        )
        offset = end + 1
    if len(lines) != len(process.fundamental_labels):
        return None
    return tuple(lines)


def _sector_dedup_key(sector: LCColorSector) -> tuple[object, ...]:
    return (
        sector.kind,
        tuple(
            (
                line.fundamental_label,
                line.antifundamental_label,
                line.adjoint_labels,
                line.singlet_labels,
            )
            for line in sector.open_color_lines
        ),
        sector.trace_labels,
        sector.singlet_labels,
        sector.word_labels,
        sector.closed_traces,
    )


def _cyclic_words(labels: Sequence[int]) -> tuple[tuple[int, ...], ...]:
    """Every cyclic order of ``labels``, written from the minimum label (an
    unfolded orientation is its own word)."""

    ordered = sorted(int(label) for label in labels)
    first, rest = ordered[0], ordered[1:]
    return tuple((first, *order) for order in permutations(rest))


def _line_trace_sectors(
    fundamental_legs,
    antifundamental_legs,
    adjoint_labels: Sequence[int],
    singlet_labels: tuple[int, ...],
    partitions: Sequence[Sequence[Sequence[int]]],
    *,
    first_id: int,
    color_accuracy: str,
) -> list[LCColorSector]:
    """The ``"lines-and-traces"`` sectors of the given gluon groupings: the
    open lines over the gluons outside the traces (as for open lines) times
    every cyclic word of each trace; ordered by (number of traces, trace
    words, open-line word)."""

    candidates: list[tuple[tuple[object, ...], LCColorSector]] = []
    seen: set[tuple[object, ...]] = set()
    for partition in partitions:
        groups = tuple(
            tuple(sorted(int(label) for label in group)) for group in partition
        )
        traced = {label for group in groups for label in group}
        if (
            not groups
            or any(len(group) < 2 for group in groups)
            or len(traced) != sum(len(group) for group in groups)
            or not traced <= set(adjoint_labels)
        ):
            raise ValueError(f"invalid closed-trace grouping {partition!r}")
        remaining = tuple(label for label in adjoint_labels if label not in traced)
        if not fundamental_legs and (remaining or len(groups) < 2):
            raise ValueError(
                f"closed-trace grouping {partition!r} without an open line must "
                "trace every gluon in two or more traces"
            )
        trace_choices = [_cyclic_words(group) for group in sorted(groups)]
        for antifundamental_permutation in permutations(antifundamental_legs):
            for adjoint_allocation in _iter_ordered_adjoint_allocations(
                remaining,
                len(fundamental_legs),
            ):
                lines = tuple(
                    LCOpenColorLine(
                        fundamental_label=fundamental.label,
                        antifundamental_label=antifundamental.label,
                        adjoint_labels=tuple(adjoint_allocation[index]),
                    )
                    for index, (fundamental, antifundamental) in enumerate(
                        zip(fundamental_legs, antifundamental_permutation, strict=True)
                    )
                )
                for word_labels in _iter_open_line_color_words(
                    lines,
                    include_block_permutations=color_accuracy != "lc",
                ):
                    for traces in product(*trace_choices):
                        closed = tuple(sorted(traces))
                        sector = LCColorSector(
                            id=0,
                            kind="lines-and-traces",
                            open_color_lines=lines,
                            singlet_labels=singlet_labels,
                            word_labels=word_labels,
                            closed_traces=closed,
                        )
                        key = _sector_dedup_key(sector)
                        if key in seen:
                            continue
                        seen.add(key)
                        candidates.append(((len(closed), closed, word_labels), sector))
    candidates.sort(key=lambda item: item[0])
    return [
        replace(sector, id=first_id + index)
        for index, (_key, sector) in enumerate(candidates)
    ]


def _iter_open_line_color_words(
    lines: tuple[LCOpenColorLine, ...],
    *,
    include_block_permutations: bool = False,
) -> tuple[tuple[int, ...], ...]:
    """Return explicit colour words for one open-line pairing/allocation."""

    if not include_block_permutations or len(lines) < 2:
        return (tuple(label for line in lines for label in line.coloured_labels),)
    words: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()
    for line_permutation in permutations(lines):
        word = tuple(
            label for line in line_permutation for label in line.coloured_labels
        )
        if word in seen:
            continue
        seen.add(word)
        words.append(word)
    return tuple(words)


def _ordered_open_line_blocks(
    word: tuple[int, ...],
    lines: tuple[LCOpenColorLine, ...],
) -> tuple[tuple[int, ...], ...] | None:
    remaining = list(lines)
    blocks: list[tuple[int, ...]] = []
    offset = 0
    while offset < len(word):
        matched_index = None
        for index, line in enumerate(remaining):
            block = line.coloured_labels
            if word[offset : offset + len(block)] == block:
                matched_index = index
                blocks.append(block)
                offset += len(block)
                break
        if matched_index is None:
            return None
        remaining.pop(matched_index)
    if remaining:
        return None
    return tuple(blocks)


def _iter_ordered_adjoint_allocations(
    adjoint_labels: tuple[int, ...],
    line_count: int,
) -> Iterable[tuple[tuple[int, ...], ...]]:
    if line_count <= 0:
        yield ()
        return
    for ordered_adjoint_labels in permutations(adjoint_labels):
        yield from _iter_split_ordered_sequence(
            tuple(ordered_adjoint_labels),
            line_count,
        )


def _iter_ordered_label_allocations(
    labels: tuple[int, ...],
    line_count: int,
) -> Iterable[tuple[tuple[int, ...], ...]]:
    if line_count <= 0:
        yield ()
        return
    if not labels:
        yield tuple(() for _ in range(line_count))
        return
    buckets: list[list[int]] = [[] for _ in range(line_count)]
    yield from _assign_unordered_labels_to_buckets(labels, buckets, 0)


def _assign_unordered_labels_to_buckets(
    labels: tuple[int, ...],
    buckets: list[list[int]],
    index: int,
) -> Iterable[tuple[tuple[int, ...], ...]]:
    if index == len(labels):
        yield tuple(tuple(bucket) for bucket in buckets)
        return
    label = labels[index]
    for bucket in buckets:
        bucket.append(label)
        yield from _assign_unordered_labels_to_buckets(labels, buckets, index + 1)
        bucket.pop()


def _iter_split_ordered_sequence(
    sequence: tuple[int, ...],
    bin_count: int,
) -> Iterable[tuple[tuple[int, ...], ...]]:
    if bin_count == 1:
        yield (sequence,)
        return
    for split_index in range(len(sequence) + 1):
        head = sequence[:split_index]
        for tail in _iter_split_ordered_sequence(
            sequence[split_index:],
            bin_count - 1,
        ):
            yield (head, *tail)
