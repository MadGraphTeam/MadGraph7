# SPDX-License-Identifier: 0BSD
"""The packaged prepared-model packs are built from the current model compiler.

Every pack records the digest of the model-compiler sources it was produced
with. A change to those sources (``src/pyamplicol/models/*.py``, the physics
modules) leaves the committed packs stale until they are regenerated, which
is done once before a tag. This release contract runs with the release build
mode (the tag-time release workflows), not on every pull request.
"""

from __future__ import annotations

import os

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
