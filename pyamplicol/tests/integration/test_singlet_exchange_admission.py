# SPDX-License-Identifier: 0BSD
"""One admission of colour-singlet exchanges for the listing, the dry run and
generation.

``pyamplicol model processes`` (``list_request_processes``), the dry run
(``Generator.plan``) and generation decide a request with a colour singlet
from a vertex with gluons alone the same way, in every tree mode: with the
closed-trace groupings the mode carries as lines-and-traces sectors. A closed
trace beside an open line (``g g > t t~`` through the HEFT ``H g g``), closed
traces alone (``g g > g g``) and a singlet joining two quark lines beside a
trace (``g g > t t~ u u~``) are listed and served; a request a mode does not
serve is refused by all three with the same typed error and reason (the eager
mode and a singlet joining two quark lines).
"""

from __future__ import annotations

import importlib.util
from dataclasses import replace
from pathlib import Path

import pytest

from pyamplicol import Generator, ModelSource, ProcessSet
from pyamplicol.assets.prepared_models import (
    BUILTIN_SM_HEFT_JIT_O2,
    packaged_prepared_model_path,
)
from pyamplicol.config import (
    ColorConfig,
    EvaluatorConfig,
    EvaluatorOptimizationConfig,
    GenerationConfig,
    GenerationRelationDiscoveryConfig,
    GenerationValidationConfig,
    ModelConfig,
    ProcessConfig,
    RunConfig,
)
from pyamplicol.generation.process_listing import list_request_processes
from pyamplicol.generation.singlet_exchange import SingletExchangeColourError

_MODES = ("compiled", "recurrence", "on-the-fly", "eager")

_CASES = (
    pytest.param(
        "g g > t t~", {"QCD": 0, "QED": 1, "HIG": 1}, id="trace-beside-a-line"
    ),
    pytest.param(
        "g g > t t~ u u~",
        {"QCD": 2, "QED": 1, "HIG": 1},
        id="singlet-between-lines-beside-a-trace",
    ),
    pytest.param("g g > g g", {"QCD": 0, "QED": 0, "HIG": 2}, id="traces-alone"),
    pytest.param(
        "d~ d > t~ t g", {"QCD": 1, "QED": 1, "HIG": 1}, id="singlet-between-lines"
    ),
)
# The (process, mode) pairs refused, typed; every other one is served.
_REFUSED = {("g g > t t~ u u~", "eager"), ("d~ d > t~ t g", "eager")}


def _config(mode: str, orders: dict[str, int]) -> RunConfig:
    return RunConfig(
        action="generate",
        model=ModelConfig(source="built-in-sm-heft", cache=False),
        color=ColorConfig(accuracy="lc"),
        process=ProcessConfig(
            coupling_order_policy="explicit", max_coupling_orders=orders
        ),
        generation=GenerationConfig(
            workers=1,
            emit_api_bundle=False,
            relation_discovery=GenerationRelationDiscoveryConfig(mode="off"),
            validation=GenerationValidationConfig(
                enabled=False, post_build_validation=False
            ),
        ),
        evaluator=EvaluatorConfig(
            execution_mode=mode,
            optimization=EvaluatorOptimizationConfig(cores=1),
        ),
    )


def _refusal(call) -> str | None:
    try:
        call()
    except SingletExchangeColourError as error:
        return str(error)
    return None


@pytest.mark.parametrize("mode", _MODES)
@pytest.mark.parametrize(("process", "orders"), _CASES)
def test_listing_plan_and_generation_agree(
    tmp_path: Path, process: str, orders, mode: str
) -> None:
    """The listing, the dry run and generation admit the same requests and
    refuse the others with the same reason, which names the modes that serve
    the request."""

    if importlib.util.find_spec("pyamplicol._rusticol") is None:
        pytest.skip("the Rusticol extension has not been built")
    config = _config(mode, orders)
    listed = _refusal(
        lambda: list_request_processes(config, ProcessSet.from_expressions((process,)))
    )
    with packaged_prepared_model_path(BUILTIN_SM_HEFT_JIT_O2) as path:
        planned = _refusal(
            lambda: Generator(replace(config, model=ModelConfig())).plan(
                process,
                model=ModelSource.from_path(path)
                if mode in ("compiled", "eager")
                else ModelSource.built_in_sm_heft(),
            )
        )
    output = tmp_path / "artifact"
    generated = _refusal(
        lambda: Generator(config).generate(
            process, output, model=ModelSource.built_in_sm_heft()
        )
    )
    if (process, mode) in _REFUSED:
        assert listed and planned and generated, (listed, planned, generated)
        reason = min((listed, planned, generated), key=len)
        assert all(text.endswith(reason) for text in (listed, planned, generated))
        assert "compiled, recurrence or on-the-fly" in reason
        assert not output.exists()
        return
    assert listed is None and planned is None and generated is None, (
        listed,
        planned,
        generated,
    )
