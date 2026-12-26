# SPDX-License-Identifier: 0BSD
"""The automatic colour catalogue at LC and NLC (public route).

``CorrelatorConfig.all_color(through_order=k)`` declares the process's
complete catalogue of colour histories, expanded on its colour legs.
``ObservableSlice.generate`` decides whether to prune a slice for the
inclusive virtual alone from the declaration as the process resolves it, so
an automatic catalogue prunes with its histories' seed tables as the same
histories given explicitly do. Before, the decision read only the explicit
histories: at LC and NLC the slice was pruned inclusively and every
automatic catalogue was refused ("an LC/NLC slice pruned for the inclusive
virtual cannot serve directed colour histories").
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

POINT = [
    [500.0, 0.0, 0.0, 500.0],
    [500.0, 0.0, 0.0, -500.0],
    [500.0, 300.0, 0.0, 400.0],
    [500.0, -300.0, 0.0, -400.0],
]
SCALE = 8315.0
PROCESSES = ("u u~ > d d~", "u u~ > g g")


def _artifact(tmp: Path, name: str, process: str, accuracy: str, correlators):
    from pyamplicol.api import Generator
    from pyamplicol.config import resolve_config

    out = tmp / name
    card = tmp / f"{name}.toml"
    card.write_text(
        f"""
action = "generate"
[model]
source = "loop_sm"
[process]
entries = [{{ expression = {json.dumps(process)}, name = "p" }}]
loop_coupling_orders = ["QCD"]
[color]
accuracy = "{accuracy}"
[generation]
output = "{out}"
"""
    )
    Generator(resolve_config(card)).generate(process, out, correlators=correlators)
    return out


def _histories_and_values(artifact: Path):
    from pyamplicol import CorrelatedRequest, Runtime

    runtime = Runtime.load(artifact)
    histories = tuple(runtime.available_color_correlations())
    ids = [history.id for history in histories if history.id != "born"]
    grouped = runtime.evaluate_correlated_many(
        [POINT], {name: CorrelatedRequest(name) for name in ids}, mu_r2=[SCALE]
    )
    values = {
        name: (repr(grouped[name].born_values), repr(grouped[name].values))
        for name in ids
    }
    return histories, values


@pytest.fixture(scope="module")
def explicit_histories(tmp_path_factory):
    """Per process: the histories the automatic catalogue declares, read
    from a full-colour artifact (a route that never pruned)."""

    from pyamplicol import CorrelatorConfig, Runtime

    root = tmp_path_factory.mktemp("catalogue")
    found = {}
    for index, process in enumerate(PROCESSES):
        artifact = _artifact(
            root,
            f"catalogue-{index}",
            process,
            "full",
            CorrelatorConfig.all_color(through_order=1),
        )
        found[process] = tuple(
            history
            for history in Runtime.load(artifact).available_color_correlations()
            if history.id != "born"
        )
        assert any(history.bra for history in found[process])
    return found


@pytest.mark.loop_physics
@pytest.mark.parametrize("accuracy", ("full", "lc", "nlc"))
@pytest.mark.parametrize("process", PROCESSES)
def test_the_automatic_catalogue_equals_its_explicit_histories(
    explicit_histories, process, accuracy, tmp_path
):
    """loop_sm with QCD corrections: all_color(through_order=1) is served
    at full colour, LC and NLC, with the same histories and bit-identical
    values (Born and virtual coefficients of every history) as the same
    histories declared explicitly."""

    from pyamplicol import CorrelatorConfig

    automatic = _histories_and_values(
        _artifact(
            tmp_path,
            "automatic",
            process,
            accuracy,
            CorrelatorConfig.all_color(through_order=1),
        )
    )
    explicit = _histories_and_values(
        _artifact(
            tmp_path,
            "explicit",
            process,
            accuracy,
            CorrelatorConfig(color_correlations=explicit_histories[process]),
        )
    )
    assert automatic[0] == explicit[0]
    assert automatic[1] == explicit[1]


@pytest.mark.loop_physics
def test_directed_histories_on_an_inclusively_pruned_slice_are_a_listed_refusal(
    loop_native,
):
    """A caller that prunes a slice itself (``LoopSlice.generate`` with its
    default pruning) and then declares a directed history through
    ``ObservableSlice.of`` is refused with the listed key
    ``directed-histories-on-pruned-slice`` (a ``ValueError`` too, as
    before), naming the history; the public route never reaches it."""

    from pyamplicol.color.correlator_matrices import ColorCorrelator
    from pyamplicol.correlators import CorrelatorConfig
    from pyamplicol.loops.v2.assemble import LoopSlice, SliceRequest
    from pyamplicol.loops.v2.observables import ObservableSlice
    from pyamplicol.loops.v2.refusals import (
        LOOP_ADMISSION_REFUSALS,
        LoopRequestUnsupported,
    )
    from pyamplicol.models.loading import compile_model_source

    assert "directed-histories-on-pruned-slice" in {
        refusal.key for refusal in LOOP_ADMISSION_REFUSALS
    }
    slice_ = LoopSlice.generate(
        compile_model_source("loop_sm"),
        SliceRequest(
            "u u~ > d d~", {"QCD": 2, "QED": 0}, {"QCD": 4, "QED": 0}, accuracy="lc"
        ),
        loop_native,
    )
    assert slice_.colour_pruned
    with pytest.raises(LoopRequestUnsupported) as refused:
        ObservableSlice.of(
            slice_,
            correlators=CorrelatorConfig(
                color_correlations=(ColorCorrelator.dipole("T13", 1, 3),)
            ),
        )
    assert isinstance(refused.value, ValueError)
    assert refused.value.key == "directed-histories-on-pruned-slice"
    assert "'T13'" in str(refused.value)
