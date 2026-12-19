# SPDX-License-Identifier: 0BSD
# ruff: noqa: E501 -- embedded native client sources have their own formatting.
"""The public colour axis of lines-and-traces flows in the native SDKs.

A flow of open colour lines times closed gluon traces has the ID
``flow:<open-line word>|<trace>|...``; its public word lists the ID's labels
in ID order, so that it covers every coloured external label exactly once
(the physics-extraction contract), while the ID's ``|`` segments keep the
partition into lines and traces. The C ABI, C++, Fortran 2008 and Rust
clients read the same IDs and words in the recurrence and on-the-fly modes:
an open line with a trace (``g g > t t~``), two traces without an open line
(``g g > g g`` through two Higgs bosons) and a three-gluon trace beside the
top line (``t g > t g g``).
"""

from __future__ import annotations

import importlib.util
import json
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
from tests.integration.test_runtime_selector_api_parity import (
    _compile_probe,
    _source_environment,
)
from tests.integration.test_runtime_selector_api_parity import (
    native_sdk as _native_sdk_fixture,
)

native_sdk = _native_sdk_fixture

_MODES = ("recurrence", "on-the-fly")
_PROCESSES = (
    pytest.param("g g > t t~", {"QCD": 0, "QED": 1, "HIG": 1}, id="line-and-trace"),
    pytest.param("g g > g g", {"QCD": 0, "QED": 0, "HIG": 2}, id="two-traces"),
    pytest.param(
        "t g > t g g",
        {"QCD": 3, "QED": 1, "HIG": 1},
        id="three-gluon-trace",
        marks=pytest.mark.loop_nightly,
    ),
)

_C_PROBE = r"""
#include <rusticol.h>
#include <stdio.h>

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    RusticolRuntimeHandle *runtime = NULL;
    if (rusticol_runtime_load(argv[1], argv[2], NULL, &runtime) != RUSTICOL_STATUS_OK) return 10;
    size_t count = 0, required = 0;
    if (rusticol_runtime_color_count(runtime, &count) != RUSTICOL_STATUS_OK) return 11;
    for (size_t index = 0; index < count; ++index) {
        char id[512];
        size_t word[64];
        size_t length = 0;
        if (rusticol_runtime_color_id(runtime, index, id, sizeof(id), &required) != RUSTICOL_STATUS_OK) return 12;
        if (rusticol_runtime_color_word(runtime, index, word, 64, &length) != RUSTICOL_STATUS_OK) return 13;
        printf("color %s", id);
        for (size_t position = 0; position < length; ++position) printf(" %zu", word[position]);
        printf("\n");
    }
    return rusticol_runtime_free(runtime) == RUSTICOL_STATUS_OK ? 0 : 14;
}
"""

_CPP_PROBE = r"""
#include <rusticol.hpp>
#include <cstdio>

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    rusticol::Runtime runtime(argv[1], argv[2]);
    for (const auto &color : runtime.colors()) {
        std::printf("color %s", color.id.c_str());
        for (const auto label : color.word) std::printf(" %zu", static_cast<std::size_t>(label));
        std::printf("\n");
    }
}
"""

_RUST_PROBE = r"""
#[allow(dead_code)]
mod rusticol {
    include!(env!("RUSTICOL_RUST_SOURCE"));
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let arguments = std::env::args().collect::<Vec<_>>();
    if arguments.len() != 3 {
        return Err("missing artifact or process".into());
    }
    let runtime = rusticol::Runtime::load(&arguments[1], Some(&arguments[2]), None)?;
    for color in runtime.colors()? {
        let word = color
            .word
            .iter()
            .map(|label| format!(" {label}"))
            .collect::<String>();
        println!("color {}{}", color.id, word);
    }
    Ok(())
}
"""

_FORTRAN_PROBE = r"""
program color_word_probe
  use, intrinsic :: iso_c_binding
  use rusticol
  implicit none
  type(rusticol_runtime) :: runtime
  type(rusticol_color_component), allocatable :: colors(:)
  character(len=4096) :: artifact, process
  integer(c_int) :: status
  integer :: index, position

  if (command_argument_count() /= 2) stop 2
  call get_command_argument(1, artifact)
  call get_command_argument(2, process)
  call runtime%load(trim(artifact), trim(process), ierr=status)
  if (status /= RUSTICOL_STATUS_OK) stop 10
  colors = runtime%colors()
  do index = 1, size(colors)
    write(*, '(A,A)', advance='no') 'color ', trim(colors(index)%id)
    do position = 1, size(colors(index)%word)
      write(*, '(1X,I0)', advance='no') colors(index)%word(position)
    end do
    write(*, '(A)') ''
  end do
  call runtime%close()
end program color_word_probe
"""

_PROBES = {
    "c": _C_PROBE,
    "cpp": _CPP_PROBE,
    "fortran": _FORTRAN_PROBE,
    "rust": _RUST_PROBE,
}


def _config(mode: str, orders: dict[str, int]) -> RunConfig:
    return RunConfig(
        action="generate",
        model=ModelConfig(cache=False),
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


@pytest.fixture(scope="module")
def probes(native_sdk, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    return {
        language: _compile_probe(
            language, source, native_sdk, tmp_path_factory.mktemp(f"probe-{language}")
        )
        for language, source in _PROBES.items()
    }


def _id_labels(identifier: str) -> list[int]:
    return [
        int(label)
        for segment in identifier.removeprefix("flow:").split("|")
        for label in segment.split(",")
        if label
    ]


def _sdk_colours(
    binary: Path, artifact: Path, process: str
) -> list[tuple[str, list[int]]]:
    completed = subprocess.run(
        [str(binary), str(artifact), process],
        env=_source_environment(),
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    rows = []
    for line in completed.stdout.splitlines():
        fields = line.split()
        if fields and fields[0] == "color":
            rows.append((fields[1], [int(label) for label in fields[2:]]))
    return rows


@pytest.mark.parametrize(("process", "orders"), _PROCESSES)
def test_lines_and_traces_words_agree_in_every_sdk_and_lane(
    probes, tmp_path: Path, process: str, orders
) -> None:
    if importlib.util.find_spec("pyamplicol._rusticol") is None:
        pytest.skip("the Rusticol extension has not been built")
    views: dict[tuple[str, str], list[tuple[str, list[int]]]] = {}
    for mode in _MODES:
        artifact = tmp_path / mode
        Generator(_config(mode, orders)).generate(
            process, artifact, model=ModelSource.built_in_sm_heft()
        )
        python = [
            (flow.id, list(flow.word))
            for flow in Runtime.load(artifact).physics.color_flows
        ]
        views[("python", mode)] = python
        for language, binary in probes.items():
            views[(language, mode)] = _sdk_colours(binary, artifact, process)
    reference = views[("python", "recurrence")]
    traced = [(identifier, word) for identifier, word in reference if "|" in identifier]
    assert traced
    coloured = {label for identifier, word in reference for label in word}
    for identifier, word in traced:
        # The word is the ID's labels in ID order and covers every coloured
        # external label once.
        assert word == _id_labels(identifier), identifier
        assert sorted(word) == sorted(coloured), identifier
    for view, rows in views.items():
        assert {identifier: word for identifier, word in rows} == dict(reference), view
    assert json.dumps(sorted(dict(reference))) == json.dumps(
        sorted(dict(views[("python", "on-the-fly")]))
    )
