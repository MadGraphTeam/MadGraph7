# SPDX-License-Identifier: 0BSD
"""The code identity is the same on every target and closed over the package.

``_internal.versions.first_party_sources_sha256`` digests the files the rule
includes (``package_file_class`` is ``"code"``: the Python sources and the
data the code reads to shape a result) and declares every other kind of file
of an installed package by class. These tests hold the rule to what the
identity means:

- closure: every file of the checkout's package, with what a wheel stages for
  each target, is either included or of a declared class;
- portability: two installations that differ in every target-specific file
  have one identity, and a compiled model saved by one is read by the other;
- discrimination: an edit of a Python source or of a code-read data file
  still changes the identity, and a compiled model of a pre-floor build is
  still refused.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from pyamplicol._internal import versions

PACKAGE = Path(versions.__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "build_backend"

# What a wheel puts into the package for one target and that differs between
# targets (``build_backend/sdk.py`` ``build_sdk`` and the maturin wheel).
TARGETS = {
    "x86_64-unknown-linux-gnu": {
        "_rusticol.cpython-311-x86_64-linux-gnu.so": b"\x7fELF x86_64",
        "_sdk/lib/librusticol_capi.a": b"!<arch> x86_64",
        "_sdk/lib/librusticol_capi.a.xz": b"\xfd7zXZ x86_64",
    },
    "aarch64-apple-darwin": {
        "_rusticol.cpython-311-darwin.so": b"\xcf\xfa\xed\xfe arm64",
        ".dylibs/libgmp.10.dylib": b"\xcf\xfa\xed\xfe gmp",
        "_sdk/lib/librusticol_capi.a": b"!<arch> arm64",
        "_sdk/lib/librusticol_capi.a.xz": b"\xfd7zXZ arm64",
    },
    "x86_64-pc-windows-msvc": {
        "_rusticol.cp311-win_amd64.pyd": b"MZ amd64",
        "_sdk/lib/rusticol_capi.lib": b"!<arch> msvc",
        "_sdk/lib/rusticol_capi.lib.xz": b"\xfd7zXZ msvc",
    },
}


def _backend():
    if str(BACKEND) not in sys.path:
        sys.path.insert(0, str(BACKEND))
    import _pyamplicol_build
    import sdk

    return _pyamplicol_build, sdk


def _target_layer(target: str) -> dict[str, bytes]:
    """The files of one target's wheel that are not in the checkout: the
    SDK the build stages (headers and bindings, the static archive of the
    target, ``link.json`` and ``metadata.json`` naming it), the native
    extension and its bundled libraries, and the build record."""

    _backend_module, sdk = _backend()
    files = {
        f"_sdk/{destination}": (ROOT / source).read_bytes()
        for source, destination in sdk.SDK_SOURCES
    }
    files.update(TARGETS[target])
    archive = next(name for name in TARGETS[target] if name.startswith("_sdk/lib/"))
    files["_sdk/metadata.json"] = json.dumps(
        {
            "abi_version": 1,
            "archive": archive.removeprefix("_sdk/"),
            "rust_source": "rust/rusticol.rs",
            "schema_version": 1,
            "target": target,
            "version": "1.0.3",
        },
        indent=2,
        sort_keys=True,
    ).encode()
    files["_sdk/link.json"] = json.dumps(
        {"frameworks": [], "system_libraries": [target], "target": target}
    ).encode()
    files["_build_info.json"] = json.dumps(
        {"schema_version": 1, "publishable": True, "target": target}
    ).encode()
    return files


def _staged_wheel_files(tmp_path: Path) -> set[str]:
    """The files the wheel build stages into the package besides the SDK and
    the native module, produced by the build backend's own staging steps on
    an overlay of this checkout: the examples, the profiling campaign's
    runtime, the native module's stub and the runtime schemas."""

    backend, _sdk = _backend()
    overlay = tmp_path / "overlay"
    package = overlay / "src" / "pyamplicol"
    package.mkdir(parents=True)
    shutil.copytree(ROOT / "examples", overlay / "examples")
    shutil.copytree(
        PACKAGE / "_profiling_campaign",
        package / "_profiling_campaign",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    for relative in (
        "tools/performance_report",
        "tools/developer/legacy_oracle",
        "schemas",
    ):
        shutil.copytree(
            ROOT / relative,
            overlay / relative,
            ignore=shutil.ignore_patterns("__pycache__"),
        )
    for relative in (
        "tools/ci/memory_watchdog.py",
        "tools/developer/legacy_amplicol.py",
        "rust/crates/rusticol-python/stubs/pyamplicol/_rusticol.pyi",
    ):
        (overlay / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, overlay / relative)
    backend._stage_packaged_examples(overlay)
    backend._stage_packaged_profiling_campaign(overlay)
    backend._stage_python_stub(overlay)
    backend._stage_runtime_resources(overlay)
    return {
        path.relative_to(package).as_posix()
        for path in package.rglob("*")
        if path.is_file()
    }


@pytest.mark.skipif(not BACKEND.is_dir(), reason="needs the source checkout")
def test_every_package_file_is_included_or_declared(tmp_path):
    """Every regular file of the checkout's package, with what a wheel adds
    for each target, is included in the identity or matched by a declared
    class; a file of a new kind fails here until the rule decides it. No
    target-specific file, staged example or report runtime is included."""

    checkout = {
        path.relative_to(PACKAGE).as_posix()
        for path in PACKAGE.rglob("*")
        if path.is_file()
    }
    staged = _staged_wheel_files(tmp_path)
    targets = {name for target in TARGETS for name in _target_layer(target)}
    undecided = sorted(
        relative
        for relative in checkout | staged | targets
        if versions.package_file_class(relative) is None
    )
    assert undecided == [], f"files of no declared kind: {undecided}"
    leaked = sorted(
        relative
        for relative in (staged - checkout) | targets
        if versions.package_file_class(relative) == "code"
    )
    assert leaked == [], f"wheel-only files in the identity: {leaked}"
    # Every class the rule names is a documented one.
    classes = {versions.package_file_class(relative) for relative in checkout}
    assert classes - {"code"} <= set(versions._DECLARED_CLASSES)


@pytest.mark.skipif(not BACKEND.is_dir(), reason="needs the source checkout")
def test_the_wheel_adds_files_only_where_the_rule_knows_them():
    """The wheel's own include list (``[tool.maturin] include`` entries not
    restricted to the sdist) stages only the SDK below the package, which the
    closure test covers; a new wheel include forces a look at the rule."""

    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    wheel_includes = [
        entry
        for entry in pyproject["tool"]["maturin"]["include"]
        if not isinstance(entry, dict) or entry.get("format") != ["sdist"]
    ]
    assert wheel_includes == [
        {
            "path": "_sdk/**/*",
            "from": "out-dir",
            "to": "pyamplicol/",
            "crate-name": "rusticol-python",
        }
    ]


def _code_copy(target: Path) -> Path:
    """The package's sources at ``target``: the checkout's package without
    its shipped assets, byte-compiled files, native libraries, staged SDK
    products and build record (named here, not by the rule under test)."""

    def ignore(directory: str, names: list[str]) -> set[str]:
        base = Path(directory)
        relative = base.relative_to(PACKAGE).parts
        return {
            name
            for name in names
            if name in {"__pycache__", "_build_info.json"}
            or (not relative and name == "assets")
            or Path(name).suffix in {".pyc", ".so", ".pyd", ".dylib", ".dll"}
            or (
                relative[:1] == ("_sdk",)
                and not name.endswith(".py")
                and (base / name).is_file()
            )
        }

    shutil.copytree(PACKAGE, target, ignore=ignore)
    return target


def _install(root: Path, target: str, *, assets: bytes) -> Path:
    package = _code_copy(root / "pyamplicol")
    for relative, data in _target_layer(target).items():
        path = package / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    # The wheel-owned prepared packs differ per target too.
    pack = package / "assets" / "prepared_models" / "builtin_sm.pyamplicol-model"
    pack.parent.mkdir(parents=True)
    pack.write_bytes(assets)
    return package


def test_the_identity_is_the_same_on_every_target(tmp_path):
    """Two installations that differ in every target-specific file (the
    target named by the SDK metadata, the static archive, the native
    libraries, the build record, the prepared packs) have the identity of
    this package; on the earlier rule the SDK metadata and archive entered."""

    linux = _install(tmp_path / "linux", "x86_64-unknown-linux-gnu", assets=b"x86")
    darwin = _install(tmp_path / "darwin", "aarch64-apple-darwin", assets=b"arm")
    windows = _install(tmp_path / "windows", "x86_64-pc-windows-msvc", assets=b"w")
    digest = versions.first_party_sources_sha256(linux)
    assert versions.first_party_sources_sha256(darwin) == digest
    assert versions.first_party_sources_sha256(windows) == digest
    assert versions.first_party_sources_sha256() == digest


def test_an_edit_of_code_or_of_code_read_data_changes_the_identity(tmp_path):
    """The identity stays as strict on real code changes: one edited Python
    source, or one edited data file the code reads to shape a result (the
    shipped loop colour declarations), gives another digest."""

    package = _install(tmp_path / "linux", "x86_64-unknown-linux-gnu", assets=b"x")
    baseline = versions.first_party_sources_sha256(package)
    source = package / "models" / "loading.py"
    original = source.read_bytes()
    source.write_bytes(original + b"\n")
    assert versions.first_party_sources_sha256(package) != baseline
    source.write_bytes(original)
    assert versions.first_party_sources_sha256(package) == baseline
    declarations = package / "models" / "loop_color_declarations" / "loop_sm.json"
    declarations.write_bytes(declarations.read_bytes() + b" ")
    assert versions.first_party_sources_sha256(package) != baseline


_PORTABLE_MODEL = """
import sys
from pathlib import Path

root, action, source, saved = sys.argv[1:]
sys.path.insert(0, root)
import pyamplicol
from pyamplicol import ModelSource

installed = Path(pyamplicol.__file__).resolve().parent
assert installed == (Path(root) / "pyamplicol").resolve()
if action == "write":
    ModelSource.from_path(source).compile(use_cache=False).write(saved)
print("READ", ModelSource.from_path(saved).compile().name)
"""


def _runnable_install(root: Path, target: str) -> Path:
    """An installation of this package for ``target`` that imports: the
    checkout's native module and shipped assets are linked in, and the SDK
    (its target, archive and link record) is the target's."""

    package = _code_copy(root / "pyamplicol")
    for relative, data in _target_layer(target).items():
        if relative.startswith("_sdk/"):
            path = package / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    (package / "assets").symlink_to(PACKAGE / "assets", target_is_directory=True)
    for native in PACKAGE.glob("_rusticol*"):
        if native.suffix in {".so", ".pyd"}:
            (package / native.name).symlink_to(native)
    return package


def test_a_compiled_model_saved_on_one_target_is_read_on_another(tmp_path):
    """A portable compiled model (``.pyAmplicol-model.json``) written by an
    installation for one target is read by an installation of the same
    sources for another target (the reviewer's experiment: the two differ in
    the SDK's target, archive and link record). The earlier rule refused it
    with "compiled model dependency fingerprint mismatch"."""

    linux = _runnable_install(tmp_path / "linux", "x86_64-unknown-linux-gnu")
    darwin = _runnable_install(tmp_path / "darwin", "aarch64-apple-darwin")
    source = PACKAGE / "assets" / "models" / "json" / "scalars" / "scalars.json"
    saved = tmp_path / "scalars.pyAmplicol-model.json"
    environment = {
        **os.environ,
        "PYAMPLICOL_CACHE_DIR": str(tmp_path / "cache"),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    for root, action in ((linux.parent, "write"), (darwin.parent, "read")):
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                _PORTABLE_MODEL,
                str(root),
                action,
                str(source),
                str(saved),
            ],
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr[-3000:]
        assert completed.stdout.strip().endswith("READ scalars"), completed.stdout


def test_a_compiled_model_of_a_pre_floor_build_is_refused(tmp_path):
    """The floor stands: a compiled model whose producer is a pre-floor
    build's (the fingerprint without the code identity) is refused with the
    regenerate sentence, through the loader and through ``ModelSource``."""

    from pyamplicol import ModelSource
    from pyamplicol.api.errors import ModelError
    from pyamplicol.models.loading import CompiledModel, compile_model_source

    source = PACKAGE / "assets" / "models" / "json" / "scalars" / "scalars.json"
    compiled = compile_model_source(source, cache_dir=tmp_path / "cache")
    saved = compiled.write(tmp_path / "current.pyAmplicol-model.json")
    payload = json.loads(Path(saved).read_text(encoding="utf-8"))
    CompiledModel.from_dict(payload)  # this build's file is read
    producer = dict(payload["producer"])
    for key in ("sources_sha256", "native_build_inputs_sha256"):
        producer.pop(key)
    stale = tmp_path / "pre-floor.pyAmplicol-model.json"
    stale.write_text(json.dumps({**payload, "producer": producer}), encoding="utf-8")
    with pytest.raises(ValueError, match="dependency fingerprint mismatch; regenerate"):
        CompiledModel.from_dict(json.loads(stale.read_text(encoding="utf-8")))
    with pytest.raises(ModelError, match="regenerate the model"):
        ModelSource.from_path(stale).compile()


def _linked_data(package: Path, elsewhere: Path) -> Path:
    """``package``'s ``models/loop_color_declarations`` moved to
    ``elsewhere`` and linked back in its place: the same bytes, read through
    a directory link (a layout an installer or a developer may produce)."""

    data = package / "models" / "loop_color_declarations"
    shutil.move(data, elsewhere)
    data.symlink_to(elsewhere, target_is_directory=True)
    return elsewhere


def test_a_linked_data_directory_has_the_identity_of_its_bytes(tmp_path):
    """The code-read data reached through a directory link enters the
    identity under its logical path: the linked layout has the flat one's
    identity (the earlier walk skipped the link: another identity, and an
    edit behind the link went unseen), and an edit behind the link changes
    it. A compiled model saved by the flat installation is read by the
    linked one (it was refused, "dependency fingerprint mismatch")."""

    flat = _runnable_install(tmp_path / "flat", "x86_64-unknown-linux-gnu")
    linked = _runnable_install(tmp_path / "linked", "x86_64-unknown-linux-gnu")
    shared = _linked_data(linked, tmp_path / "shared-declarations")
    digest = versions.first_party_sources_sha256(flat)
    assert versions.first_party_sources_sha256(linked) == digest

    source = PACKAGE / "assets" / "models" / "json" / "scalars" / "scalars.json"
    saved = tmp_path / "scalars.pyAmplicol-model.json"
    environment = {
        **os.environ,
        "PYAMPLICOL_CACHE_DIR": str(tmp_path / "cache"),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    for root, action in ((flat.parent, "write"), (linked.parent, "read")):
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                _PORTABLE_MODEL,
                str(root),
                action,
                str(source),
                str(saved),
            ],
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr[-3000:]
        assert completed.stdout.strip().endswith("READ scalars"), completed.stdout

    declarations = shared / "loop_sm.json"
    declarations.write_bytes(declarations.read_bytes() + b" ")
    assert versions.first_party_sources_sha256(linked) != digest


def test_a_directory_link_cycle_is_walked_once(tmp_path):
    """A directory link back to an ancestor is not followed again: the walk
    ends, and the files are found once under their first logical paths."""

    package = _code_copy(tmp_path / "pyamplicol")
    (package / "models" / "loop").symlink_to(package, target_is_directory=True)
    digest = versions.first_party_sources_sha256(package)
    (package / "models" / "loop").unlink()
    assert versions.first_party_sources_sha256(package) == digest
