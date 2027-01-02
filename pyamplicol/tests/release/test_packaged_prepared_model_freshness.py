# SPDX-License-Identifier: 0BSD
"""The packaged prepared-model packs are built from the current model compiler.

Every bundle's compiled model records the digest of the model-compiler sources
it was produced with, and its sidecar metadata repeats it. A change to those
sources (``src/pyamplicol/models/*.py``, the physics modules) leaves the
committed packs stale until they are regenerated, which is done once before a
tag. This release contract runs with the release build mode (the tag-time
release workflows), not on every pull request; the construction test always
runs.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import zipfile
from pathlib import Path

import pytest

from tools.release import prepare_release_prepared_models as producer


@pytest.mark.skipif(
    os.environ.get("PYAMPLICOL_BUILD_MODE") != "release",
    reason="a release contract: checked with PYAMPLICOL_BUILD_MODE=release",
)
def test_every_packaged_prepared_model_is_built_from_the_current_compiler() -> None:
    stale = producer.stale_packaged_prepared_models()
    assert not stale, (
        "packaged prepared-model packs built with another model compiler "
        f"(current {producer.model_compiler_digest()}): " + "; ".join(stale)
    )


def _copy_tree(tmp_path: Path) -> Path:
    """The model-compiler sources and both stores of this checkout."""

    root = tmp_path / "checkout"
    package = producer.ROOT / "src" / "pyamplicol"
    for relative in ("models", "_internal/physics"):
        shutil.copytree(
            package / relative,
            root / "src/pyamplicol" / relative,
            ignore=shutil.ignore_patterns("__pycache__"),
        )
    (root / "src/pyamplicol/processes").mkdir(parents=True)
    shutil.copy2(
        package / "processes/core_syntax.py", root / "src/pyamplicol/processes"
    )
    for store in producer.PREPARED_MODEL_STORES:
        shutil.copytree(producer.ROOT / store, root / store)
    return root


def _rewrite_embedded_digest(bundle: Path, digest: str) -> None:
    """The same bundle with its compiled model claiming another compiler."""

    member = "model/model.pyAmplicol-model.json"
    with zipfile.ZipFile(bundle) as archive:
        items = [(info, archive.read(info.filename)) for info in archive.infolist()]
    with zipfile.ZipFile(bundle, "w") as archive:
        for info, payload in items:
            if info.filename == member:
                compiled = json.loads(payload)
                compiled["producer"]["model_compiler_sha256"] = digest
                payload = json.dumps(compiled).encode()
            archive.writestr(info, payload)


def test_an_old_bundle_with_fresh_metadata_is_stale(tmp_path: Path) -> None:
    """A bundle built by another compiler, beside metadata that claims the
    current compiler with that bundle's own size and SHA-256, is stale: the
    contract reads the digest embedded in the bundle."""

    root = _copy_tree(tmp_path)
    current = producer.model_compiler_digest(root)
    old = "0" * 64
    store = root / producer.PREPARED_MODEL_STORES[0]
    bundle = store / "built-in-sm-jit-o2-x86_64.pyamplicol-model"
    _rewrite_embedded_digest(bundle, old)
    metadata_path = store / "built-in-sm-jit-o2-x86_64.metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    payload = bundle.read_bytes()
    metadata["producer"]["model_compiler_sha256"] = current
    metadata["bundle_size"] = len(payload)
    metadata["bundle_sha256"] = hashlib.sha256(payload).hexdigest()
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    stale = producer.stale_packaged_prepared_models(root)
    assert any(
        "built-in-sm-jit-o2-x86_64.pyamplicol-model" in entry
        and old in entry
        and current in entry
        for entry in stale
    ), stale
    assert any(
        "built-in-sm-jit-o2-x86_64.metadata.json" in entry and old in entry
        for entry in stale
    ), stale
