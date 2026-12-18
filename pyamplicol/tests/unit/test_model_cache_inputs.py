# SPDX-License-Identifier: 0BSD
"""Every file a model compile reads is an input of the model cache's key.

A compile from the model cache is served without reading the model source
again, so the key must change whenever a file the compile reads changes.
These tests record, with an audit hook on ``open``, every file a cold compile
reads for one model of each source kind (a JSON model with its restriction
by default, by name and by file; a UFO directory by default and by name; the
built-in SM; a saved compiled model; a prepared pack), and assert:

- each file read below the model's own directory, changed alone, changes the
  cache key (a miss); the byte-compiled modules of a UFO directory are the
  interpreter's copies of its sources, which are keyed;
- each file read below the package is in the code identity (or is the native
  module, keyed by its build-input digest);
- a saved compiled model and a prepared pack are read on every compile and
  nothing of them is cached.

Files read outside the model's directory and the package belong to the
interpreter, Symbolica and ufo-model-loader, whose versions are part of the
key (``compiler_fingerprint``).
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from pyamplicol._internal import versions
from pyamplicol.models import loading

PACKAGE = Path(versions.__file__).resolve().parents[1]
MODELS = PACKAGE / "assets" / "models"

_RECORDED: list[str] | None = None


def _record_open(event: str, arguments: tuple[object, ...]) -> None:
    # Classified by the path as opened (made absolute, never resolved): a
    # file read through a directory link belongs to the model it is read in.
    if _RECORDED is not None and event == "open" and arguments:
        path = arguments[0]
        if isinstance(path, str | bytes | os.PathLike):
            _RECORDED.append(os.path.abspath(os.fsdecode(path)))


sys.addaudithook(_record_open)


def _reads(action: Callable[[], object]) -> tuple[object, set[Path]]:
    """``action()`` and the regular files it opened."""

    global _RECORDED
    _RECORDED = []
    try:
        result = action()
    finally:
        recorded, _RECORDED = _RECORDED, None
    return result, {Path(path) for path in recorded if Path(path).is_file()}


def _cache_key(source: Path, restriction: str, cache_dir: Path) -> Path:
    kind, resolved, _payload = loading._detect_model_source_payload(source)
    options = loading.ModelCompileOptions(restriction=restriction)
    return loading._compilation_cache_identity(
        kind, resolved, options=options, cache_dir=cache_dir
    )[2]


def _json_model(tmp_path: Path) -> Path:
    root = tmp_path / "json-model"
    shutil.copytree(MODELS / "json" / "scalars", root)
    default = json.loads((root / "restrict_default.json").read_text())
    (root / "restrict_alt.json").write_text(json.dumps({**default, "lam": [3.0, 0.0]}))
    return root / "scalars.json"


def _ufo_model(tmp_path: Path) -> Path:
    root = tmp_path / "ufo-model"
    shutil.copytree(
        MODELS / "ufo" / "scalars", root, ignore=shutil.ignore_patterns("__pycache__")
    )
    shutil.copy(root / "restrict_default.dat", root / "restrict_alt.dat")
    return root


def _ufo_linked_model(tmp_path: Path) -> Path:
    """The scalars UFO whose ``lam`` its ``parameters.py`` reads from
    ``tables/lambda.txt`` (1.0), ``tables`` being a link to a directory
    outside the model."""

    root = _ufo_model(tmp_path)
    shared = tmp_path / "shared-tables"
    shared.mkdir()
    (shared / "lambda.txt").write_text("1.0")
    (root / "tables").symlink_to(shared, target_is_directory=True)
    parameters = root / "parameters.py"
    text = parameters.read_text()
    assert text.count("value=1.0,") == 1
    parameters.write_text(
        text.replace(
            "from .object_library", "from pathlib import Path\nfrom .object_library", 1
        ).replace(
            "value=1.0,",
            "value=float("
            '(Path(__file__).parent / "tables" / "lambda.txt").read_text()),',
            1,
        )
    )
    return root


CASES = {
    "json-default": (_json_model, "default", "restrict_default.json"),
    "ufo-linked": (_ufo_linked_model, "default", "restrict_default.dat"),
    "json-named": (_json_model, "alt", "restrict_alt.json"),
    "json-file": (_json_model, "FILE:restrict_alt.json", "restrict_alt.json"),
    "ufo-default": (_ufo_model, "default", "restrict_default.dat"),
    "ufo-named": (_ufo_model, "alt", "restrict_alt.dat"),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_every_file_a_compile_reads_below_the_model_is_keyed(case, tmp_path):
    """Each file a cold compile of the model reads below its directory,
    changed alone, gives another cache key; the restriction the compile
    applies is among them."""

    build, restriction, restriction_file = CASES[case]
    source = build(tmp_path)
    model_root = source if source.is_dir() else source.parent
    if restriction.startswith("FILE:"):
        restriction = str(model_root / restriction.removeprefix("FILE:"))
    cache_dir = tmp_path / "cache"
    _compiled, reads = _reads(
        lambda: loading.compile_model_source(
            source, restriction=restriction, cache_dir=cache_dir
        )
    )
    below = sorted(
        path
        for path in reads
        if path.is_relative_to(model_root) and "__pycache__" not in path.parts
    )
    assert model_root / restriction_file in below
    key = _cache_key(source, restriction, cache_dir)
    assert key.is_file()  # the compile wrote this entry
    unkeyed = []
    for path in below:
        original = path.read_bytes()
        path.write_bytes(original + b"\n")
        try:
            if _cache_key(source, restriction, cache_dir) == key:
                unkeyed.append(path.relative_to(model_root).as_posix())
        finally:
            path.write_bytes(original)
    assert unkeyed == [], f"read by the compile but not in its cache key: {unkeyed}"
    assert _cache_key(source, restriction, cache_dir) == key


def test_a_linked_model_subdirectory_has_the_digest_of_its_bytes(tmp_path):
    """A UFO whose ``tables`` directory is a link has the source digest of
    the same model with an ordinary ``tables`` directory of the same bytes
    (the link's files enter under their logical paths)."""

    linked = _ufo_linked_model(tmp_path / "linked")
    flat = tmp_path / "flat" / "ufo-model"
    shutil.copytree(linked, flat, symlinks=False)
    assert not (flat / "tables").is_symlink()
    assert loading._source_digest("ufo", linked) == loading._source_digest("ufo", flat)


def test_an_edit_behind_a_directory_link_is_not_served_from_the_cache(tmp_path):
    """A UFO reading ``tables/lambda.txt`` through a linked ``tables``
    directory: after the table changes from 1.0 to 2.0, the warm model cache
    gives what a cold compile gives (it gave the stale 1.0: the directory
    digest did not enter the link)."""

    source = _ufo_linked_model(tmp_path)

    def lam(use_cache: bool = True) -> float:
        compiled = loading.compile_model_source(
            source,
            restriction="none",
            cache_dir=tmp_path / "cache",
            use_cache=use_cache,
        )
        return compiled.parameter_defaults["lam"][0]

    assert lam() == 1.0
    (tmp_path / "shared-tables" / "lambda.txt").write_text("2.0")
    assert lam() == 2.0
    assert lam(use_cache=False) == 2.0


@pytest.mark.parametrize("case", ["built-in-sm", "json-default", "ufo-default"])
def test_every_package_file_a_compile_reads_is_in_the_code_identity(case, tmp_path):
    """The package files a cold compile reads are the package's code (in the
    code identity) or its native module (in the identity by its build-input
    digest): no shipped asset or other package data shapes a compile
    unkeyed."""

    if case == "built-in-sm":
        source: object = "built-in-sm"
    else:
        build, _restriction, _file = CASES[case]
        source = build(tmp_path)
    _compiled, reads = _reads(
        lambda: loading.compile_model_source(source, cache_dir=tmp_path / "cache")
    )
    outside = sorted(
        relative
        for path in reads
        if path.is_relative_to(PACKAGE)
        for relative in (path.relative_to(PACKAGE).as_posix(),)
        if versions.package_file_class(relative)
        not in {"code", "native-libraries", "byte-compiled"}
    )
    assert outside == []


def test_a_saved_compiled_model_and_a_prepared_pack_are_never_cached(tmp_path):
    """A saved compiled model and a prepared pack are read on every compile
    (each compile opens the file itself) and leave nothing in the model
    cache, so no cached result can outlive a change of them."""

    from pyamplicol.config import EvaluatorConfig
    from pyamplicol.models.prepared_compile import prepare_model_bundle

    source = _json_model(tmp_path)
    compiled = loading.compile_model_source(source, cache_dir=tmp_path / "build")
    saved = Path(compiled.write(tmp_path / "saved" / "scalars.pyAmplicol-model.json"))
    # The built-in SM prepares in about 15 s (the scalars model in about 110 s).
    builtin = loading.compile_model_source("built-in-sm", cache_dir=tmp_path / "build")
    pack = tmp_path / "pack" / "sm.pyamplicol-model"
    pack.parent.mkdir()
    prepare_model_bundle(builtin, pack, evaluator=EvaluatorConfig(backend="jit"))
    cache_dir = tmp_path / "cache"
    for path in (saved, pack):
        for _attempt in range(2):
            _model, reads = _reads(
                lambda path=path: loading.compile_model_source(
                    path, cache_dir=cache_dir
                )
            )
            assert path.resolve() in reads
            assert {read for read in reads if read.parent == path.parent.resolve()} == {
                path.resolve()
            }
    assert not cache_dir.exists() or list(cache_dir.iterdir()) == []


_POINT = [
    [10.0, 0.0, 0.0, 10.0],
    [10.0, 0.0, 0.0, -10.0],
    [10.0, 6.0, 0.0, 8.0],
    [10.0, -6.0, 0.0, -8.0],
]


def _value(model, output: Path) -> complex:
    from pyamplicol import Generator, Runtime
    from pyamplicol.config import Action, EvaluatorConfig, RunConfig

    Generator(
        RunConfig(
            action=Action.GENERATE,
            evaluator=EvaluatorConfig(execution_mode="compiled"),
        )
    ).generate("scalar_0 scalar_0 > scalar_0 scalar_0", output, model=model)
    (value,) = Runtime.load(output).evaluate([_POINT])
    return complex(value)


def test_an_edited_default_restriction_is_not_served_from_the_model_cache(tmp_path):
    """The reviewer's sequence: a copy of the shipped scalars JSON model with
    its default restriction ``lam = 1`` gives 0.5 at the point; after only
    ``restrict_default.json`` is changed to ``lam = 2``, the warm model cache
    gives what a fresh compile gives, 2.0 (it gave the stale 0.5)."""

    from pyamplicol import ModelSource

    root = tmp_path / "scalars"
    shutil.copytree(MODELS / "json" / "scalars", root)
    cache = tmp_path / "model-cache"

    def compiled(use_cache: bool = True):
        return ModelSource.from_path(root / "scalars.json").compile(
            cache_dir=cache, use_cache=use_cache
        )

    assert _value(compiled(), tmp_path / "first") == pytest.approx(
        0.5, rel=1e-12, abs=0.0
    )
    restriction = root / "restrict_default.json"
    card = json.loads(restriction.read_text())
    restriction.write_text(json.dumps({**card, "lam": [2.0, 0.0]}))
    warm = _value(compiled(), tmp_path / "warm")
    fresh = _value(compiled(use_cache=False), tmp_path / "fresh")
    assert fresh == pytest.approx(2.0, rel=1e-12, abs=0.0)
    assert warm == pytest.approx(fresh, rel=1e-12, abs=0.0)
