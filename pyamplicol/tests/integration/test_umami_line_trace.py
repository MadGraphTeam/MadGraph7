# SPDX-License-Identifier: 0BSD
"""API-bundle (UMAMI) export of lines-and-traces colour flows.

A lines-and-traces LC flow (``flow:<open lines>|<trace>|...``, built-in SM +
HEFT through Higgs exchanges) is exported on the same sector axis as the
native selectors: every non-zero native flow is an exported member under its
native ID, the members of the channels sum to the inclusive value at a
point (LC and full colour), every member evaluated through the compiled C
provider equals its native selection, and the Les Houches colour tags give
each open chain and each oriented closed trace its own disjoint tags, a
trace's last gluon wrapping onto its first (incoming legs swap their slots).
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from pyamplicol import Generator, ModelSource, Runtime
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
from pyamplicol.generation.phase_space import massive_rambo_final_state
from tests.integration.test_umami_api import (
    Provider,
    _batch,
    _config_executable,
    _library,
    _member_input,
)

_NIGHTLY = pytest.mark.loop_nightly
_MASSES = {6: 173.0}


def _config(mode: str, accuracy: str, orders: dict[str, int]) -> RunConfig:
    return RunConfig(
        action="generate",
        model=ModelConfig(cache=False),
        color=ColorConfig(accuracy=accuracy),
        process=ProcessConfig(
            coupling_order_policy="explicit", max_coupling_orders=orders
        ),
        generation=GenerationConfig(
            workers=1,
            emit_api_bundle=True,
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


def _point(runtime: Runtime) -> tuple[tuple[float, ...], ...]:
    masses = [
        _MASSES.get(abs(particle.pdg_id), 0.0)
        for particle in runtime.physics.external_particles
    ]
    sqrt_s, (m1, m2) = 1000.0, masses[:2]
    s = sqrt_s * sqrt_s
    p = math.sqrt((s - (m1 + m2) ** 2) * (s - (m1 - m2) ** 2)) / (2 * sqrt_s)
    final = massive_rambo_final_state(
        len(masses) - 2, sqrt_s=sqrt_s, masses=masses[2:], seed=3
    )
    return (
        (math.hypot(p, m1), 0.0, 0.0, p),
        (math.hypot(p, m2), 0.0, 0.0, -p),
        *(tuple(float(v) for v in momentum) for momentum in final),
    )


def _traces(color_id: str) -> list[list[int]]:
    return [
        [int(label) for label in part.split(",")]
        for part in color_id.removeprefix("flow:").split("|")[1:]
    ]


def _assert_trace_cycles(color_id: str, tags, incoming: int) -> None:
    """Each closed trace of ``color_id`` is one cycle of its own tags: in the
    all-outgoing convention gluon ``k`` carries colour ``c_k`` and
    anticolour ``c_(k-1)``, cyclically, and no other leg uses them."""

    outgoing = [
        tuple(reversed(pair)) if slot < incoming else tuple(pair)
        for slot, pair in enumerate(tags)
    ]
    used: set[int] = set()
    for trace in _traces(color_id):
        pairs = [outgoing[label - 1] for label in trace]
        colours = [pair[0] for pair in pairs]
        assert all(colours), (color_id, pairs)
        for index, pair in enumerate(pairs):
            assert pair[1] == colours[index - 1], (color_id, trace, pairs)
        own = set(colours)
        assert len(own) == len(trace)
        assert own.isdisjoint(used), (color_id, tags)
        used |= own
    others = {
        tag
        for slot, pair in enumerate(outgoing)
        if not any(slot + 1 in trace for trace in _traces(color_id))
        for tag in pair
        if tag
    }
    assert others.isdisjoint(used), (color_id, tags)


@pytest.fixture(scope="module")
def bundle(tmp_path_factory: pytest.TempPathFactory):
    if importlib.util.find_spec("pyamplicol._rusticol") is None:
        pytest.skip("the Rusticol extension has not been built")
    if shutil.which("make") is None or shutil.which(os.environ.get("CC", "cc")) is None:
        pytest.skip("the UMAMI provider needs make and a C compiler")
    root = tmp_path_factory.mktemp("umami-line-trace")
    cache: dict[tuple[object, ...], list[Provider]] = {}

    def build(process: str, mode: str, accuracy: str, orders) -> list[Provider]:
        key = (process, mode, accuracy, json.dumps(orders, sort_keys=True))
        if key in cache:
            return cache[key]
        artifact = root / f"a{len(cache)}"
        build_dir = root / f"b{len(cache)}"
        Generator(_config(mode, accuracy, orders)).generate(
            process, artifact, model=ModelSource.built_in_sm_heft()
        )
        completed = subprocess.run(
            [
                "make",
                "-C",
                str(artifact / "API/umami"),
                f"BUILD_DIR={build_dir}",
                f"RUSTICOL_CONFIG={_config_executable()}",
            ],
            env=dict(
                os.environ,
                PYTHONPATH=str(Path(__file__).resolve().parents[2] / "src"),
            ),
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
        assert completed.returncode == 0, completed.stdout + completed.stderr
        paths = sorted((artifact / "API/umami/providers").glob("*/metadata.json"))
        documents = [
            json.loads(path.read_text())
            for path in (paths or [artifact / "API/umami/metadata.json"])
        ]
        cache[key] = [
            Provider(
                artifact,
                build_dir,
                data,
                _library(build_dir / data["provider"]["library"]),
                [],
            )
            for data in documents
        ]
        return cache[key]

    return build


_CASES = (
    # Two closed traces, no open line (pure-Higgs g g > g g).
    pytest.param("g g > g g", {"QCD": 0, "QED": 0, "HIG": 2}, "recurrence"),
    pytest.param(
        "g g > g g", {"QCD": 0, "QED": 0, "HIG": 2}, "on-the-fly", marks=_NIGHTLY
    ),
    pytest.param(
        "g g > g g", {"QCD": 0, "QED": 0, "HIG": 2}, "compiled", marks=_NIGHTLY
    ),
    # One open line and one trace.
    pytest.param(
        "g g > t t~", {"QCD": 0, "QED": 1, "HIG": 1}, "recurrence", marks=_NIGHTLY
    ),
    pytest.param(
        "g g > t t~", {"QCD": 0, "QED": 1, "HIG": 1}, "on-the-fly", marks=_NIGHTLY
    ),
    pytest.param(
        "g g > t t~", {"QCD": 0, "QED": 1, "HIG": 1}, "compiled", marks=_NIGHTLY
    ),
    pytest.param("g g > t t~", {"QCD": 0, "QED": 1, "HIG": 1}, "eager", marks=_NIGHTLY),
    # Two cycles beside the open line.
    pytest.param(
        "g g > t t~ g g",
        {"QCD": 0, "QED": 2, "HIG": 2},
        "recurrence",
        marks=_NIGHTLY,
    ),
    pytest.param(
        "g g > t t~ g g",
        {"QCD": 0, "QED": 2, "HIG": 2},
        "on-the-fly",
        marks=_NIGHTLY,
    ),
    # A three-gluon cycle beside the open line.
    pytest.param(
        "t g > t g g", {"QCD": 3, "QED": 1, "HIG": 1}, "recurrence", marks=_NIGHTLY
    ),
    pytest.param(
        "t g > t g g", {"QCD": 3, "QED": 1, "HIG": 1}, "on-the-fly", marks=_NIGHTLY
    ),
)


@pytest.mark.parametrize("accuracy", ["lc", "full"])
@pytest.mark.parametrize(("process", "orders", "mode"), _CASES)
def test_the_exported_channels_carry_every_closed_trace_flow(
    bundle, process: str, orders, mode: str, accuracy: str
) -> None:
    (provider,) = bundle(process, mode, accuracy, orders)
    data = provider.data
    incoming = data["provider"]["incoming_count"]
    runtime = Runtime.load(provider.artifact)
    point = _point(runtime)
    inclusive = complex(runtime.evaluate([point])[0]).real
    exported: dict[str, float] = {}
    total = 0.0
    with provider.handle() as handle:
        for channel, description in enumerate(data["channels"]):
            for flavour, entry in enumerate(description["processes"]):
                for member in entry["members"]:
                    physical = member["color_id"]
                    selection = None if physical is None else [physical]
                    value = complex(
                        runtime.evaluate([point], color_flows=selection)[0]
                    ).real
                    status, outputs = _batch(
                        provider,
                        handle,
                        (_member_input(entry["runtime"], member, point),),
                        channel=channel,
                        flavour=flavour,
                    )
                    assert status == 0
                    assert outputs[0][0] == pytest.approx(
                        value, rel=2e-11, abs=1e-300
                    ), (physical, value)
                    total += value * member["factor"]
                    if physical is not None:
                        exported[physical] = value
                        if "|" in physical:
                            _assert_trace_cycles(
                                physical,
                                data["color_flows"][member["color_flows"]],
                                incoming,
                            )
    assert total == pytest.approx(inclusive, rel=1e-12, abs=0.0)
    if accuracy != "lc":
        return
    nonzero = {
        flow.id
        for flow in runtime.physics.color_flows
        if complex(runtime.evaluate([point], color_flows=[flow.id])[0]).real
    }
    assert any("|" in flow_id for flow_id in nonzero)
    assert nonzero <= set(exported)
