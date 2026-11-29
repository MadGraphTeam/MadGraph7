# SPDX-License-Identifier: 0BSD
"""What a QCD-only loop request leaves out, said where it matters.

A request whose only correction is the strong one computes the loops of
QCD-circulating species only (MadLoop's ``[virt=QCD]`` selection). Where the
Born trees of a squared-order sector join the coloured legs in more than one
way (more than one exchange partition, ``poles.separated_exchange``), the
gluon exchanges across the W, Z, photon or Higgs lines are no such loop and do
not cancel: the sector is not the complete order-alpha_s correction.
``subset_sectors`` decides it for a request, ``notice_text`` words it;
generation, the dry run, ``check`` and the description of a stored artifact
all use these two. Nothing here changes what is computed, and nothing is
stored: a loaded artifact's answer follows from its request and its model."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

# The request of the complete correction of a Standard Model sector (where it is
# admitted: the notice does not check that).
COMPLETE_MODEL = "loop_qcd_qed_sm"
COMPLETE_CORRECTIONS = ("QCD", "QED")


def subset_sectors(
    compiled: Any, request: Any, dag: Any = None
) -> tuple[tuple[tuple[str, int], ...], ...]:
    """The served squared-order sectors of ``request`` (a ``SliceRequest``)
    that are not the complete order-alpha_s correction: none unless its only
    correction is the model's strong one, then those whose dressed Born
    amplitude orders (``poles.dressed_orders``) have more than one exchange
    partition (``poles.separated_exchange``). ``dag``: the structural Born
    DAG of the request, compiled here when None."""

    from pyamplicol.loops.covariant_model import source_rules
    from pyamplicol.loops.graphs import _species_orders_from_rules
    from pyamplicol.models.external import CompiledUFOModel
    from pyamplicol.processes.model import build_model_process_ir

    from .artifact import born_amplitude_orders
    from .assemble import exchange_partitions, selected_sectors
    from .blocks import _born_roots
    from .ew_policy import correction_orders, request_corrections
    from .families import add_orders
    from .poles import dressed_orders, separated_exchange

    raw = getattr(compiled, "raw_loop_model", None)
    if raw is None or getattr(request, "contribution", "virtual") == "loop-induced":
        return ()
    strong = correction_orders(compiled, request.fixed_parameters).strong
    if (
        strong is None
        or set(request_corrections(compiled, request)) != {strong}
        or not _other_coupling(request.exact_loop_orders, strong)
    ):
        return ()
    process = build_model_process_ir(
        request.process, compiled.ir, color_accuracy="full"
    )
    colours = {int(p.pdg_code): abs(int(p.color)) for p in compiled.ir.particles}
    charged = frozenset(
        leg.label for leg in process.legs if colours.get(int(leg.pdg), 1) != 1
    )
    if len(charged) < 4:
        # Colour conservation: a component holds two coloured legs or none.
        return ()
    if dag is None:
        _orders, dag = born_amplitude_orders(
            compiled, request.process, request.born_orders, request.particle_veto
        )
    roots = _born_roots(dag, CompiledUFOModel(compiled))
    partitions = exchange_partitions(
        dag,
        {root.root_id: root.coupling_orders for root in roots},
        _species_orders_from_rules(
            (pdgs, order) for pdgs, orders in source_rules(raw) for order in orders
        ),
        frozenset({strong}),
        charged,
        len(process.legs),
    )
    sectors: dict[Any, set[Any]] = {}
    for born in partitions:
        for orders in request.exact_loop_orders:
            loop = add_orders(tuple(orders.items()))
            sectors.setdefault(add_orders(born, loop), set()).add((born, loop))
    if request.squared_orders:
        sectors = selected_sectors(sectors, request.squared_orders, request.process)
    return tuple(
        sector
        for sector in sorted(sectors)
        if separated_exchange(
            (
                partition
                for order in dressed_orders(partitions, sector, strong)
                for partition in partitions[order]
            ),
            abelian=False,
        )
    )


def _other_coupling(loops: Iterable[Mapping[str, int]], correction: str) -> bool:
    """Whether a loop order holds a coupling besides ``correction`` (else every
    tree line is joined at that coupling's vertices: one partition)."""

    return any(
        power and name != correction
        for orders in loops
        for name, power in orders.items()
    )


def notice_text(
    process: str,
    sectors: Sequence[Sequence[tuple[str, int]]],
    correction: str = "QCD",
) -> str:
    """The notice of ``process`` for its sectors of ``subset_sectors``."""

    names = ", ".join(
        " ".join(f"{name}^{power}" for name, power in sector) for sector in sectors
    )
    one = len(sectors) == 1
    return (
        f"{process}, sector{'' if one else 's'} {names}: a [{correction}] request "
        "serves the loops of the model's QCD loop species (MadLoop's "
        f"[virt={correction}] selection). The Born of "
        f"{'this sector joins its' if one else 'each of these sectors joins its'} "
        "quark lines in more than one way, so this is not the complete "
        "order-alpha_s correction. Completeness needs the electroweak particles in "
        "the loops as well: for the Standard Model, the joint "
        f"[{', '.join(COMPLETE_CORRECTIONS)}] correction of {COMPLETE_MODEL} at full "
        f"colour, selecting {'this squared order' if one else 'these squared orders'}, "
        "where that request is admitted."
    )


def request_notice(
    compiled: Any, request: Any, process: str, dag: Any = None
) -> str | None:
    """The notice of a request serving ``process``; None where it does not
    apply."""

    sectors = subset_sectors(compiled, request, dag)
    if not sectors:
        return None
    from .ew_policy import correction_orders

    strong = correction_orders(compiled, request.fixed_parameters).strong
    assert strong is not None  # ``subset_sectors`` names sectors only then
    return notice_text(process, sectors, strong)


def stored_model(root: Path) -> Any:
    """The compiled model an artifact stores."""

    from pyamplicol.models.loading import CompiledModel

    payload = json.loads((root / "model" / "compiled-model.json").read_text())
    return CompiledModel.from_dict(payload, validate_fingerprint=False)


def stored_notice(
    record: Mapping[str, Any], process: str, model: Callable[[], Any]
) -> str | None:
    """The notice of a stored process: ``record`` its request record
    (``artifact.request_record``), ``model`` reads the artifact's model
    (``stored_model``), called only for a Born-interfered request of one
    correction whose loop orders hold another coupling."""

    loops = record["loop_orders"]
    loops = [loops] if isinstance(loops, Mapping) else loops
    corrections = record["corrections"] or ()
    if (
        record.get("contribution", "virtual") == "loop-induced"
        or len(corrections) != 1
        or not _other_coupling(loops, corrections[0])
    ):
        return None
    from .artifact import request_from_record

    return request_notice(model(), request_from_record(record), process)


__all__ = [
    "notice_text",
    "request_notice",
    "stored_model",
    "stored_notice",
    "subset_sectors",
]
