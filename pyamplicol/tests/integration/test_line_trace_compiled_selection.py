# SPDX-License-Identifier: 0BSD
"""Lines-and-traces sectors in the compiled mode: one sector axis.

Every LC sector of the public axis, the lines-and-traces ones included, is
an artifact of its own (``selected_color_sector_ids``) whose value is the
selection of its flow by its printed ID in the complete artifact; the
sectors sum to the inclusive value. Built-in SM + HEFT: ``g g > t t~``
through ``g g -> H* -> t t~`` beside QCD (open line and a trace) and
``g g > g g`` through Higgs exchanges alone (traces only).
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from pyamplicol import Generator, ModelSource, Runtime
from pyamplicol.api.errors import GenerationError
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

_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures/tree"
_NIGHTLY = pytest.mark.loop_nightly


def _config(mode: str, orders: dict[str, int], **selection) -> RunConfig:
    return RunConfig(
        action="generate",
        model=ModelConfig(cache=False),
        color=ColorConfig(accuracy="lc"),
        process=ProcessConfig(
            coupling_order_policy="explicit", max_coupling_orders=orders, **selection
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


def _points(tag: str, key: str):
    payload = json.loads(
        (_FIXTURES / f"madgraph-split-orders-heft-{tag}.json").read_text(
            encoding="utf-8"
        )
    )
    return next(e for e in payload["processes"] if e["process"] == key)["points"]


def _real(values) -> list[float]:
    return [complex(value).real for value in values]


_CASES = (
    pytest.param(
        "g g > t t~",
        {"QCD": 2, "QED": 1, "HIG": 1},
        ("line-trace", "g g > t t~"),
        id="line-trace",
    ),
    pytest.param(
        "g g > g g",
        {"QCD": 0, "QED": 0, "HIG": 2},
        ("line-trace-traces-only", "g g > g g QCD=0 QED=0 HIG=2"),
        id="traces-only",
        marks=_NIGHTLY,
    ),
)


@pytest.mark.parametrize(("process", "orders", "reference"), _CASES)
def test_each_sector_generated_alone_equals_its_selection(
    tmp_path: Path, process: str, orders, reference
) -> None:
    # The eager lowering takes a generation-time selection of the first
    # sector only, for every process; its flows are selected at evaluation.
    mode = "compiled"
    if importlib.util.find_spec("pyamplicol._rusticol") is None:
        pytest.skip("the Rusticol extension has not been built")
    points = _points(*reference)
    model = ModelSource.built_in_sm_heft()
    Generator(_config(mode, orders)).generate(process, tmp_path / "all", model=model)
    complete = Runtime.load(tmp_path / "all")
    ids = [flow.id for flow in complete.physics.color_flows]
    # A dry run of the compiled modes reads the compiled model (no cache).
    (record,) = (
        Generator(_config(mode, orders))
        .plan(process, model=model.compile())
        .estimated_coverage["processes"]
    )
    assert record["color_sector_count"] == len(ids)
    assert any("|" in flow for flow in ids)
    total = [0.0] * len(points)
    for index, flow in enumerate(ids):
        expected = _real(complete.evaluate(points, color_flows=[flow]))
        path = tmp_path / f"sector-{index}"
        generator = Generator(_config(mode, orders, selected_color_sector_ids=[index]))
        if "|" not in flow and not any(expected):
            # A single trace without a tree beside closed traces alone: zero
            # in the complete artifact; alone it is refused with that reason
            # or served as zero.
            try:
                generator.generate(process, path, model=model)
            except GenerationError as error:
                assert "tree" in str(error)
                continue
            assert not any(_real(Runtime.load(path).evaluate(points)))
            continue
        generator.generate(process, path, model=model)
        alone = Runtime.load(path)
        assert [entry.id for entry in alone.physics.color_flows] == [flow]
        for point, (value, target) in enumerate(
            zip(_real(alone.evaluate(points)), expected, strict=True)
        ):
            assert value == pytest.approx(target, rel=1e-12, abs=0.0), (flow, point)
            total[point] += value
    for value, target in zip(total, _real(complete.evaluate(points)), strict=True):
        assert value == pytest.approx(target, rel=1e-12, abs=0.0)
