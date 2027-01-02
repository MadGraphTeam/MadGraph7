# SPDX-License-Identifier: 0BSD
"""Generation side of LC-from-FC: the companion ``lc_extraction`` marker and
the DDM leading-colour kernel M_LC (no native code)."""

from __future__ import annotations

import dataclasses
import hashlib
import math
from fractions import Fraction
from itertools import combinations, permutations
from types import SimpleNamespace

import numpy as np
import pytest

from pyamplicol.api.errors import ArtifactError
from pyamplicol.color import build_color_plan
from pyamplicol.color.adjoint_kernel import adjoint_color_kernel
from pyamplicol.config import ColorConfig, EvaluatorConfig, ProcessConfig, RunConfig
from pyamplicol.generation import artifact_writer
from pyamplicol.generation import service as generation_service
from pyamplicol.generation.recurrence_color import (
    RecurrenceColorCodecError,
    encode_recurrence_color_contraction,
)
from pyamplicol.generation.recurrence_columnar import (
    ExactComplexRationalV1,
    RecurrenceNormalizationV1,
)
from pyamplicol.generation.recurrence_physics import (
    build_recurrence_selector_color_contraction,
    recurrence_selector_owner_sector_ids,
)
from pyamplicol.generation.recurrence_projection import (
    RecurrenceGenerationSliceV1,
    project_recurrence_process_v1,
)
from pyamplicol.generation.service import GenerationBackend
from pyamplicol.models import BuiltinSMModel
from pyamplicol.models.builtin.process_ir import build_process_ir
from pyamplicol.models.prepared_catalog import build_prepared_kernel_catalog
from pyamplicol.models.recurrence_catalog_builder import (
    build_recurrence_template_catalog,
)
from pyamplicol.runtime.recurrence_exact._color import (
    _decode_recurrence_color_contraction,
)
from tests.unit.test_recurrence_direct_artifact_metadata import (
    _digest,
    _recurrence_process,
    _selector_companion,
)

_kind = generation_service._companion_lc_extraction_kind


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


@pytest.fixture(scope="module")
def model() -> BuiltinSMModel:
    return BuiltinSMModel()


@pytest.fixture(scope="module")
def catalog(model):
    return build_recurrence_template_catalog(
        model,
        build_prepared_kernel_catalog(model),
        compiled_model_digest=_sha("lc-extraction-compiled-model"),
        prepared_kernel_pack_digest=_sha("lc-extraction-prepared-pack"),
    )


def _prepared(process: str, model, *, basis: str = "adjoint"):
    backend = GenerationBackend(
        RunConfig(
            action="generate",
            process=ProcessConfig(coupling_order_policy="explicit"),
            color=ColorConfig(accuracy="full", contraction="auto", fft_basis=basis),
            evaluator=EvaluatorConfig(execution_mode="recurrence"),
        ),
        None,
    )
    process_ir = build_process_ir(process, color_accuracy="full")
    return process_ir, backend._prepare_process_construction(process_ir, model)


def _selector_inputs(process: str, model, catalog, *, contraction: str = "auto"):
    """Selector-only main logical, complete plan and FC selector contraction."""

    process_ir, prepared = _prepared(process, model)
    plan = prepared.complete_color_plan
    logical = project_recurrence_process_v1(
        process_ir,
        plan,
        catalog,
        layout="contracted-color-union",
        normalization=RecurrenceNormalizationV1(
            factor=ExactComplexRationalV1(1, 4),
            convention="spin-colour-average-v1",
            semantic_digest=_sha("normalization"),
        ),
        generation_slice=RecurrenceGenerationSliceV1(),
        model=model,
        prefer_symmetric_group_closure_anchor=True,
    )
    fc = build_recurrence_selector_color_contraction(
        logical, plan, contraction=contraction
    )
    return logical, plan, fc


def test_selector_only_trace_basis_companion_is_owner_sum(model, catalog):
    logical, plan, fc = _selector_inputs("u u~ > d d~ g", model, catalog)
    assert plan.basis == "trace"
    assert _kind(plan, selector_only=True) == "owner-sum"
    assert _kind(plan, selector_only=True, color_contraction=fc) == "owner-sum"
    # Selector-only off (default-mode companion of a full target): no marker.
    assert _kind(plan, selector_only=False, color_contraction=fc) is None


def test_pure_gluon_trace_basis_is_owner_sum_only_unfolded_and_complete():
    process = build_process_ir("g g > g g g", color_accuracy="full")
    plan = build_color_plan(process, color_accuracy="full", basis="trace")
    assert plan.basis == "trace" and not plan.trace_reflections_folded
    # All (n-1)! traces are owners, so the plain owner sum is LC.
    assert len(plan.sectors) == 24
    assert _kind(plan, selector_only=True) == "owner-sum"
    folded = dataclasses.replace(plan, trace_reflections_folded=True)
    assert _kind(folded, selector_only=True) is None
    truncated = dataclasses.replace(plan, truncated=True)
    assert _kind(truncated, selector_only=True) is None
    closed = dataclasses.replace(
        plan,
        sectors=(
            *plan.sectors[:-1],
            dataclasses.replace(plan.sectors[-1], kind="lines-and-traces"),
        ),
    )
    assert _kind(closed, selector_only=True) is None


def _kk_rows(n: int) -> dict[tuple[int, ...], dict[tuple[int, ...], int]]:
    """Kleiss-Kuijf: every trace A(1, w) in DDM amplitudes A(1, sigma, n)."""

    rows = {}
    for rest in permutations(range(2, n + 1)):
        word = (1, *rest)
        k = word.index(n)
        alpha, beta = word[1:k], tuple(reversed(word[k + 1 :]))
        sign = -1 if len(beta) % 2 else 1
        row: dict[tuple[int, ...], int] = {}
        m = len(alpha) + len(beta)
        for positions in combinations(range(m), len(alpha)):
            a, b = iter(alpha), iter(beta)
            middle = tuple(next(a) if i in positions else next(b) for i in range(m))
            row[middle] = row.get(middle, 0) + sign
        rows[word] = row
    return rows


@pytest.mark.parametrize("process,n", (("g g > g g", 4), ("g g > g g g g", 6)))
def test_ddm_companion_lc_kernel_is_the_lc_flow_sum(process, n, model, catalog):
    logical, plan, fc = _selector_inputs(process, model, catalog)
    assert plan.basis == "adjoint"
    assert fc.symmetric_group_block is not None
    assert fc.symmetric_group_block.degree == n - 2
    assert _kind(plan, selector_only=True) is None
    assert _kind(plan, selector_only=True, color_contraction=fc) == "color-kernel"
    assert _kind(plan, selector_only=False, color_contraction=fc) is None

    owners = recurrence_selector_owner_sector_ids(logical)
    payload, summary = generation_service._companion_lc_kernel(
        logical, plan, fc, owners, contraction="auto"
    )
    assert summary["color_accuracy"] == "lc"
    assert summary["includes_color_factor"] is True
    assert summary["storage"] == "convolution-kernels"
    _, fc_summary = generation_service._encode_selector_local_color_contraction(
        logical, plan, fc, owners
    )
    for name in ("group_count", "entry_count", "factorization", "fft_provenance"):
        assert summary[name] == fc_summary[name]
    # The main decoder keeps refusing accuracy lc; only the LC path reads it.
    with pytest.raises(ArtifactError, match="invalid color accuracy"):
        _decode_recurrence_color_contraction(payload)
    decoded = _decode_recurrence_color_contraction(payload, lc_extraction=True)
    assert decoded.color_accuracy == "lc" and decoded.includes_color_factor

    labels = {leg.source_slot: int(leg.public_label) for leg in logical.external_legs}
    words = []
    for destination in range(decoded.destination_count):
        group = decoded.destination_by_group.index(destination)
        sector = logical.physical_sectors[decoded.group_sector_ids[group]]
        words.append(tuple(labels[slot] for slot in sector.word_source_slots))
    assert all(word[0] == 1 and word[-1] == n for word in words)
    size = len(words)
    exact = [[Fraction(0)] * size for _ in range(size)]
    for entry in decoded.runtime_entries():
        assert entry.coefficient_im == 0
        exact[entry.left_destination_id][entry.right_destination_id] += Fraction(
            entry.coefficient_re
        )
    # M_LC = 3^n KK^T KK exactly (it already holds L; no extra factor).
    index = {word[1:-1]: i for i, word in enumerate(words)}
    kk = np.zeros((math.factorial(n - 1), size), dtype=np.int64)
    for row, coefficients in enumerate(_kk_rows(n).values()):
        for middle, value in coefficients.items():
            kk[row, index[middle]] = value
    gram = 3**n * (kk.T @ kk)
    assert all(
        exact[i][j] == int(gram[i, j]) for i in range(size) for j in range(size)
    )
    kernel = adjoint_color_kernel(n, accuracy="lc")
    assert int(kernel[0]) == int(gram[0, 0])

    # A^dagger M_LC A equals the LC flow sum on a random amplitude vector.
    rng = np.random.default_rng(20261208)
    amplitudes = rng.normal(size=size) + 1j * rng.normal(size=size)
    dense = np.array([[float(value) for value in row] for row in exact])
    quadratic = float(np.real(np.conj(amplitudes) @ dense @ amplitudes))
    flow_sum = 3**n * float(np.sum(np.abs(kk @ amplitudes) ** 2))
    assert quadratic == pytest.approx(flow_sum, rel=1e-12)


def test_lc_kernel_requires_the_symmetric_group_fft(model, catalog):
    logical, plan, _ = _selector_inputs("g g > g g g", model, catalog)
    with pytest.raises(ValueError, match="symmetric-group FFT"):
        build_recurrence_selector_color_contraction(
            logical, plan, contraction="direct", factor_accuracy="lc"
        )
    _, _, direct = _selector_inputs(
        "g g > g g g", model, catalog, contraction="direct"
    )
    # A DDM companion without the FFT reducer falls back (no marker).
    assert _kind(plan, selector_only=True, color_contraction=direct) is None
    with pytest.raises(RecurrenceColorCodecError, match="LC color payload"):
        encode_recurrence_color_contraction(
            dataclasses.replace(direct, color_accuracy="lc"),
            sector_count=1,
            component_count=1,
            ordered_group_ids=(0,),
            destination_by_group=(0,),
            group_sector_ids=(0,),
            group_component_ids=(0,),
            sector_owner_ids=(0,),
            exact_coefficients=(),
            destination_count=1,
        )


def _selector_only_manifest(companion, *, lc_kernel_record=None, **summary):
    process = _recurrence_process()
    process.color_accuracy = "full"
    process.selector_only = True
    process.color_contraction_summary = {
        "abi": "pyamplicol-recurrence-color-contraction-v3",
        "color_accuracy": "full",
        "storage": "expanded",
        "group_count": 3,
        "component_count": 1,
        "factorization": None,
        **summary,
    }
    process.recurrence_summary = {
        "lc_flow_layout": "contracted-color-union",
        "lanes": "helicity-selector-only",
    }
    process.helicity_selector_companion = companion
    binding = {
        "abi": "pyamplicol-recurrence-process-binding-v4",
        "process_id": process.process_id,
        "schedule_digest": companion.recurrence_schedule_digest,
        "native_schedule_semantic_digest": (
            companion.recurrence_native_schedule_semantic_digest
        ),
        "process_digest": process.process_digest,
        "process_semantic_digest": companion.builder_input_sha256,
        "process_support_words": [1],
        "path": "helicity-selector-binding.bin",
        "size_bytes": 256,
        "sha256": _digest("9"),
    }
    return process, lambda: artifact_writer._recurrence_execution_manifest(
        process,
        schedule_path=None,
        binding=None,
        color_contraction_record=SimpleNamespace(size_bytes=5, sha256=_digest("0")),
        companion_binding=binding,
        lc_kernel_record=lc_kernel_record,
    )


_LC_KERNEL_CAPABILITY = "rusticol.recurrence-companion-lc-kernel.v1"


def test_owner_sum_marker_is_written_without_a_capability():
    _, plain = _selector_only_manifest(_selector_companion())
    assert "lc_extraction" not in plain()["helicity_selector_companion"]
    companion = dataclasses.replace(
        _selector_companion(), lc_extraction={"kind": "owner-sum"}
    )
    process, build = _selector_only_manifest(companion)
    manifest = build()
    assert manifest["helicity_selector_companion"]["lc_extraction"] == {
        "kind": "owner-sum"
    }
    assert _LC_KERNEL_CAPABILITY not in manifest["required_runtime_capabilities"]
    # Only selector-only companions carry the marker; unknown kinds are refused.
    process.selector_only = False
    with pytest.raises(ValueError, match="requires selector-only"):
        artifact_writer._recurrence_companion_lc_extraction(process, companion, None)
    _, unknown = _selector_only_manifest(
        dataclasses.replace(companion, lc_extraction={"kind": "owner-sum-x"})
    )
    with pytest.raises(ValueError, match="unknown recurrence companion"):
        unknown()


def test_color_kernel_marker_references_the_second_payload(model, catalog):
    logical, plan, fc = _selector_inputs("g g > g g g g", model, catalog)
    owners = recurrence_selector_owner_sector_ids(logical)
    _, fc_summary = generation_service._encode_selector_local_color_contraction(
        logical, plan, fc, owners
    )
    payload, summary = generation_service._companion_lc_kernel(
        logical, plan, fc, owners, contraction="auto"
    )
    companion = dataclasses.replace(
        _selector_companion(),
        physical_destination_count=len(owners),
        lc_extraction={"kind": "color-kernel"},
        lc_kernel_payload=payload,
        lc_kernel_summary=summary,
    )
    record = SimpleNamespace(
        size_bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest()
    )
    _, build = _selector_only_manifest(
        companion, lc_kernel_record=record, **fc_summary
    )
    manifest = build()
    selector = manifest["helicity_selector_companion"]
    assert selector["lc_extraction"] == {
        "kind": "color-kernel",
        "kernel": {
            **summary,
            "path": "color/lc_extraction.pacrclr",
            "size_bytes": len(payload),
            "sha256": record.sha256,
        },
    }
    assert record.sha256 == summary["semantic_digest"]
    capabilities = manifest["required_runtime_capabilities"]
    assert _LC_KERNEL_CAPABILITY in capabilities
    assert selector["plan"]["required_runtime_capabilities"] == capabilities
    # The kernel must share the FC reducer's shape.
    _, mismatched = _selector_only_manifest(
        companion, lc_kernel_record=record, **{**fc_summary, "sector_count": 99}
    )
    with pytest.raises(ValueError, match="disagrees with the FC colour kernel"):
        mismatched()
    _, missing = _selector_only_manifest(companion, **fc_summary)
    with pytest.raises(ValueError, match="missing its payload"):
        missing()
