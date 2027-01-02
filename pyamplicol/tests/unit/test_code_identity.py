# SPDX-License-Identifier: 0BSD
"""One code identity for every cache of formed results.

``_internal.versions.code_identity`` (the digest of every first-party source,
``first_party_sources_sha256``, and the loaded native build's input digest)
is what the model cache, the counterterm-lowering cache and the
loop-preparation cache key their entries on; none of them keeps a file list
of its own.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from pyamplicol._internal import versions

PACKAGE = Path(versions.__file__).resolve().parents[1]


def _clear_caches() -> None:
    from pyamplicol.loops import preparation_cache
    from pyamplicol.models import loading

    versions._code_identity_values.cache_clear()
    preparation_cache.code_identity.cache_clear()
    loading._COUNTERTERM_IR_FINGERPRINT.clear()


@pytest.fixture
def fake_identity(monkeypatch):
    """The shared identity replaced by a sentinel, every cache's memo of it
    cleared before and after."""

    _clear_caches()
    monkeypatch.setattr(
        versions, "_code_identity_values", lambda: ("sources-x", "native-y")
    )
    yield {"sources_sha256": "sources-x", "native_build_inputs_sha256": "native-y"}
    monkeypatch.undo()
    _clear_caches()


def _digest_fields(identity) -> set[str]:
    return {key for key in identity if key.endswith("_sha256")}


def test_the_three_caches_key_on_the_one_identity(fake_identity, monkeypatch, tmp_path):
    """Each cache's identity carries the shared one and no source digest of
    its own (the model compiler's ``model_compiler_sha256`` is the prepared
    packs' provenance, not an identity of its own); the counterterm-lowering
    key changes with the shared identity alone."""

    from pyamplicol.loops import preparation_cache
    from pyamplicol.models import compiler_entry, loading

    compiled = loading._compiler_code_identity()
    assert fake_identity.items() <= compiled.items()
    assert _digest_fields(compiled) == {*fake_identity, "model_compiler_sha256"}
    assert fake_identity.items() <= loading.compiler_fingerprint().items()
    prepared = preparation_cache.code_identity()
    assert fake_identity.items() <= prepared.items()
    assert _digest_fields(prepared) == set(fake_identity)

    class _IR:
        def to_dict(self):
            return {}

    monkeypatch.setattr(compiler_entry, "compile_ufo_model_ir", lambda *a, **k: _IR())
    monkeypatch.setattr(loading.CompiledModelIR, "from_dict", lambda payload: _IR())

    def key() -> str:
        loading._COUNTERTERM_IR_FINGERPRINT.clear()
        _ir, (_path, found) = loading._counterterm_ir(
            {"model": "probe"},
            tree_kernel_variant="probe",
            u1_projected_vertices=frozenset(),
            cache_dir=tmp_path,
        )
        return found

    first = key()
    monkeypatch.setattr(
        versions, "_code_identity_values", lambda: ("sources-z", "native-y")
    )
    assert key() != first


def _flip_one_byte(monkeypatch, changed: Path) -> None:
    original = Path.read_bytes

    def read_bytes(self):
        data = original(self)
        if self.resolve() == changed:
            return data[:-1] + bytes([data[-1] ^ 0x01])
        return data

    monkeypatch.setattr(Path, "read_bytes", read_bytes)


def _one_source_per_top_level_package() -> list[Path]:
    """A source file of every top-level package of the installed package
    whose sources the rule includes (walked, not listed; the declared
    classes, e.g. the profiling campaign, are held out by
    ``test_code_identity_portability``), and one top-level module."""

    def included(path: Path) -> bool:
        relative = path.relative_to(PACKAGE).as_posix()
        return versions.package_file_class(relative) == "code"

    picked = []
    for entry in sorted(PACKAGE.iterdir()):
        if entry.is_dir() and entry.name not in {"assets", "__pycache__"}:
            sources = sorted(path for path in entry.rglob("*.py") if included(path))
            if sources:
                picked.append(sources[0])
    picked.append(sorted(PACKAGE.glob("*.py"))[0])
    return picked


@pytest.mark.parametrize(
    "changed",
    _one_source_per_top_level_package(),
    ids=lambda path: path.relative_to(PACKAGE).as_posix(),
)
def test_one_changed_byte_in_any_package_changes_the_identity(monkeypatch, changed):
    baseline = versions.first_party_sources_sha256()
    _flip_one_byte(monkeypatch, changed)
    assert versions.first_party_sources_sha256() != baseline


def test_not_code_and_the_location_leave_the_digest_unchanged(tmp_path):
    """Two copies of the same sources at different paths give the installed
    package's digest; shipped assets, byte-compiled files, native libraries
    and an installation's build record added to one copy change nothing,
    while a data file the code reads does."""

    def copy(target: Path) -> Path:
        shutil.copytree(
            PACKAGE,
            target,
            ignore=shutil.ignore_patterns("assets", "__pycache__"),
        )
        return target

    first = copy(tmp_path / "a" / "pyamplicol")
    second = copy(tmp_path / "elsewhere" / "deeper" / "pyamplicol")
    (second / "assets" / "models").mkdir(parents=True)
    (second / "assets" / "models" / "parameters.py").write_text("x = 1\n")
    (second / "loops" / "__pycache__").mkdir(exist_ok=True)
    (second / "loops" / "__pycache__" / "native.cpython-311.pyc").write_bytes(b"pyc")
    (second / "_build_info.json").write_text("{}\n")
    (second / "_other_native.so").write_bytes(b"native")
    digest = versions.first_party_sources_sha256(first)
    assert digest == versions.first_party_sources_sha256(second)
    assert digest == versions.first_party_sources_sha256()
    declarations = second / "models" / "loop_color_declarations" / "loop_sm.json"
    declarations.write_bytes(declarations.read_bytes() + b" ")
    assert versions.first_party_sources_sha256(second) != digest
