# SPDX-License-Identifier: 0BSD
"""The release tool's model-compiler digest is the loader's."""

from __future__ import annotations

from pyamplicol.models.loading import _model_compiler_digest
from tools.release import prepare_release_prepared_models as producer


def test_the_release_tool_digest_is_the_loaders() -> None:
    assert producer.model_compiler_digest() == _model_compiler_digest()
