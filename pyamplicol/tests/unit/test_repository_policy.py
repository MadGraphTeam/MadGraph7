# SPDX-License-Identifier: 0BSD
from __future__ import annotations

import ast
import os
import re
import subprocess
import tomllib
from collections.abc import Iterable
from pathlib import Path

from pyamplicol._internal import versions

ROOT = Path(__file__).resolve().parents[2]
FIRST_PARTY_ROOTS = (
    ROOT / "src" / "pyamplicol",
    ROOT / "src" / "rusticol_config",
    ROOT / "build_backend",
    ROOT / "dependencies",
    ROOT / "tools",
    ROOT / "tests",
    ROOT / "rust",
)
SOURCE_SUFFIXES = {".py", ".rs", ".h", ".hpp", ".f90"}
IGNORED_PARTS = {
    ".agent-work",
    ".git",
    ".artifacts",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".trash",
    ".venv",
    "__pycache__",
    "PYPI_DEPLOYMENT_TEST",
    "build",
    "checkouts",
    "dist",
    "target",
    "venv",
    "wheelhouse",
}


def _is_model_asset_root(path: Path) -> bool:
    return path.name == "models" and "assets" in path.parts[:-1]


def _working_tree_model_asset_roots() -> set[Path]:
    roots: set[Path] = set()
    # Local dependency checkouts are not first-party source. The separate
    # tracked-path check still rejects misplaced assets anywhere in the repo.
    for source_root in FIRST_PARTY_ROOTS:
        for directory, child_directories, _files in os.walk(source_root):
            child_directories[:] = [
                child for child in child_directories if child not in IGNORED_PARTS
            ]
            path = Path(directory)
            if _is_model_asset_root(path.relative_to(ROOT)):
                roots.add(path)
    return roots


def _tracked_model_asset_roots(tracked_paths: Iterable[Path]) -> set[Path]:
    roots: set[Path] = set()
    for tracked_path in tracked_paths:
        for candidate in tracked_path.parents:
            if _is_model_asset_root(candidate):
                roots.add(ROOT / candidate)
    return roots


def _repository_tracked_paths() -> tuple[Path, ...]:
    result = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    tracked_paths = result.stdout.split(b"\0")
    return tuple(Path(os.fsdecode(raw_path)) for raw_path in tracked_paths if raw_path)


def _eligible(path: Path) -> bool:
    relative = path.relative_to(ROOT)
    if IGNORED_PARTS.intersection(relative.parts):
        return False
    return not relative.is_relative_to("src/pyamplicol/assets/models/ufo")


def test_first_party_source_has_explicit_0bsd_spdx_identifier() -> None:
    missing: list[str] = []
    for source_root in FIRST_PARTY_ROOTS:
        for path in source_root.rglob("*"):
            if not path.is_file() or path.suffix not in SOURCE_SUFFIXES:
                continue
            if not _eligible(path):
                continue
            # This authoritative third-party ABI header retains MadGraph's
            # license; do not relicense it or exempt the first-party adapter.
            if path in {
                ROOT / "src/pyamplicol/assets/api_templates/umami/umami.h",
                ROOT
                / "src/pyamplicol/assets/selftest"
                / "portable-64le/artifact/API/umami/umami.h",
            }:
                continue
            # ... and so does the copy generated into an artifact fixture
            if path.name == "umami.h" and path.parent.name == "umami":
                continue
            header = "\n".join(path.read_text(encoding="utf-8").splitlines()[:5])
            if "SPDX-License-Identifier: 0BSD" not in header:
                missing.append(path.relative_to(ROOT).as_posix())
    assert not missing, "missing 0BSD SPDX identifiers:\n" + "\n".join(missing)


def test_release_source_roots_contain_no_symlinks() -> None:
    links = [
        path.relative_to(ROOT).as_posix()
        for source_root in FIRST_PARTY_ROOTS
        for path in source_root.rglob("*")
        if _eligible(path) and path.is_symlink()
        # shared with madspace, copied by content (_SHARED_SYMLINKS)
        and path != ROOT / "src/pyamplicol/assets/api_templates/umami/umami.h"
    ]
    assert not links, "release source contains symlinks:\n" + "\n".join(links)


def test_model_assets_have_one_canonical_package_root() -> None:
    expected = ROOT / "src" / "pyamplicol" / "assets" / "models"
    candidates = sorted(
        _working_tree_model_asset_roots()
        | _tracked_model_asset_roots(_repository_tracked_paths())
    )
    assert candidates == [expected]


def test_tracked_model_assets_cannot_hide_below_an_ignored_work_root() -> None:
    tracked_duplicate = Path(
        ".agent-work/copy/src/pyamplicol/assets/models/MANIFEST.sha256"
    )
    assert _tracked_model_asset_roots((tracked_duplicate,)) == {
        ROOT / tracked_duplicate.parent
    }


def test_working_tree_assets_are_scoped_to_first_party_roots(
    tmp_path: Path, monkeypatch
) -> None:
    package = tmp_path / "src" / "pyamplicol"
    tools = tmp_path / "tools"
    canonical = package / "assets" / "models"
    misplaced = tools / "assets" / "models"
    dependency = tmp_path / "foreign-checkout" / "assets" / "models"
    for path in (canonical, misplaced, dependency):
        path.mkdir(parents=True)
    monkeypatch.setitem(globals(), "ROOT", tmp_path)
    monkeypatch.setitem(globals(), "FIRST_PARTY_ROOTS", (package, tools))

    assert _working_tree_model_asset_roots() == {canonical, misplaced}
    # A dependency-like name does not exempt mistakenly committed assets.
    tracked_dependency = dependency.relative_to(tmp_path) / "model.json"
    assert _tracked_model_asset_roots((tracked_dependency,)) == {dependency}


def test_vendored_ufo_sources_are_not_relicensed_as_first_party_code() -> None:
    ufo_root = ROOT / "src" / "pyamplicol" / "assets" / "models" / "ufo"
    assert ufo_root.is_dir()
    assert not any(
        "SPDX-License-Identifier: 0BSD"
        in "\n".join(path.read_text(encoding="utf-8").splitlines()[:5])
        for path in ufo_root.rglob("*.py")
    )


def test_vendored_umami_header_retains_its_upstream_license() -> None:
    directory = ROOT / "src/pyamplicol/assets/api_templates/umami"
    assert "SPDX-License-Identifier: 0BSD" not in (directory / "umami.h").read_text(
        encoding="utf-8"
    )
    assert "Copyright (c) 2009, 2013, the MadTeam." in (
        directory / "UMAMI_LICENSE"
    ).read_text(encoding="utf-8")


# The one Symbolica constructor outside symbols.py, as (file, enclosing function).
# The symbol-block allocator creates its own symbols with ``S`` directly: the
# registry's construction lock must stay off the claim's path, since a caller
# waiting for a claim may hold it (see the docstring of ``_register``).
_DIRECT_SYMBOL_CONSTRUCTOR = (
    "src/pyamplicol/_internal/physics/reservation.py",
    "_register",
)


def _symbol_construction_violations(relative: str, source: str) -> list[str]:
    violations: list[str] = []
    if "pyamplicol::" in source:
        violations.append(f"{relative}: direct pyamplicol namespace literal")
    exemptions = 1

    def visit(node: ast.AST, function: str | None) -> None:
        if isinstance(node, ast.Call):
            check(node, function)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            function = node.name if function is None else f"{function}.{node.name}"
        for child in ast.iter_child_nodes(node):
            visit(child, function)

    def check(node: ast.Call, function: str | None) -> None:
        nonlocal exemptions
        if (
            isinstance(node.func, ast.Name)
            and node.func.id == "str"
            and node.args
            and isinstance(node.args[0], ast.Attribute)
            and isinstance(node.args[0].value, ast.Name)
            and node.args[0].value.id == "symbols"
        ):
            violations.append(
                f"{relative}:{node.lineno}: str(symbols.*) drops its namespace"
            )
        is_symbol_constructor = (
            isinstance(node.func, ast.Name) and node.func.id == "S"
        ) or (isinstance(node.func, ast.Attribute) and node.func.attr == "S")
        if not is_symbol_constructor:
            return
        literal = (
            node.args[0].value
            if node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
            else None
        )
        if literal in {"spenso::f", "spenso::t"}:
            return
        if (relative, function) == _DIRECT_SYMBOL_CONSTRUCTOR and exemptions:
            exemptions -= 1
            return
        violations.append(
            f"{relative}:{node.lineno}: Symbolica S(...) bypasses symbols.py"
        )

    visit(ast.parse(source, filename=relative), None)
    return violations


def test_pyamplicol_symbolica_heads_are_owned_by_the_central_registry() -> None:
    package_root = ROOT / "src" / "pyamplicol"
    registry = package_root / "_internal" / "physics" / "symbols.py"
    violations: list[str] = []
    for path in sorted(package_root.rglob("*.py")):
        if path == registry:
            continue
        violations += _symbol_construction_violations(
            path.relative_to(ROOT).as_posix(), path.read_text(encoding="utf-8")
        )
    assert not violations, "non-central Symbolica symbol construction:\n" + "\n".join(
        violations
    )


def test_the_direct_symbol_constructor_exemption_is_one_call() -> None:
    relative, function = _DIRECT_SYMBOL_CONSTRUCTOR
    source = (ROOT / relative).read_text(encoding="utf-8")
    assert not _symbol_construction_violations(relative, source)

    # Any other constructor of the same file is reported: elsewhere in the
    # file, in another scope of that name, and a second one in the function.
    last = source.count("\n")
    for extra in (
        'S("x")\n',
        'def other():\n    return S("x")\n',
        f'class Other:\n    def {function}(self):\n        return S("x")\n',
        f"def {function}(name):\n    return S(name)\n",
    ):
        violations = _symbol_construction_violations(relative, source + extra)
        assert len(violations) == 1, extra
        assert violations[0].startswith(f"{relative}:")
        line = int(violations[0].split(":")[1])
        assert line > last
        assert violations[0].endswith("Symbolica S(...) bypasses symbols.py")

    # The exempted call is reported in every other file.
    elsewhere = _symbol_construction_violations(
        "src/pyamplicol/_internal/physics/parameters.py", source
    )
    assert len(elsewhere) == 1


def test_python_rust_and_release_lock_wire_versions_are_identical() -> None:
    release = tomllib.loads(
        (ROOT / "dependencies" / "release-lock.toml").read_text(encoding="utf-8")
    )["abis"]
    rust = (ROOT / "rust/crates/rusticol-core/src/lib.rs").read_text(encoding="utf-8")
    contracts = {
        "python_api": "PYTHON_API_VERSION",
        "toml": "TOML_SCHEMA_VERSION",
        "compiled_model": "COMPILED_MODEL_SCHEMA_VERSION",
        "process_artifact": "PROCESS_ARTIFACT_SCHEMA_VERSION",
        "runtime_physics": "RUNTIME_PHYSICS_SCHEMA_VERSION",
        "c_abi": "C_ABI_VERSION",
    }
    for lock_name, constant_name in contracts.items():
        python_value = getattr(versions, constant_name)
        match = re.search(
            rf"pub const {constant_name}: u32 = (\d+);",
            rust,
        )
        assert match is not None, constant_name
        assert int(match.group(1)) == python_value == release[lock_name]

    match = re.search(
        r'pub const SYMBOLICA_SERIALIZATION_ABI: &str = "([^"]+)";',
        rust,
    )
    assert match is not None
    assert (
        match.group(1)
        == versions.SYMBOLICA_SERIALIZATION_ABI
        == release["symbolica_serialization"]
    )

    from pyamplicol.generation.eager_tables import (
        EAGER_PLAN_ABI,
        EAGER_SELECTOR_DOMAINS_ABI,
    )
    from pyamplicol.models.prepared import (
        EAGER_KERNEL_ABI,
        PREPARED_KERNEL_VARIANT_ABI,
        PREPARED_MODEL_BUNDLE_SCHEMA_VERSION,
    )

    string_contracts = {
        "eager_kernel": EAGER_KERNEL_ABI,
        "eager_plan": EAGER_PLAN_ABI,
        "eager_selector_domains": EAGER_SELECTOR_DOMAINS_ABI,
    }
    rust_eager_tables = (
        ROOT / "rust/crates/rusticol-core/src/eager_tables.rs"
    ).read_text(encoding="utf-8")
    for lock_name, python_value in string_contracts.items():
        rust_name = lock_name.upper() + "_ABI"
        match = re.search(
            rf'pub const {rust_name}: &str = "([^"]+)";',
            rust_eager_tables,
        )
        assert match is not None, rust_name
        assert match.group(1) == python_value == release[lock_name]

    eager_manifest = (
        ROOT / "rust/crates/rusticol-core/src/engine/eager_manifest.rs"
    ).read_text(encoding="utf-8")
    match = re.search(
        r'const SYMJIT_APPLICATION_STORAGE_V4_ABI: &str = "([^"]+)";',
        eager_manifest,
    )
    assert match is not None
    assert (
        match.group(1)
        == versions.SYMJIT_APPLICATION_ABI
        == release["symjit_application"]
    )
    assert release["prepared_model_bundle"] == PREPARED_MODEL_BUNDLE_SCHEMA_VERSION
    assert release["prepared_kernel_variant"] == PREPARED_KERNEL_VARIANT_ABI


def _git_pins_of_workspace_manifests() -> dict[str, set[str]]:
    """Every ``git = ..., rev = ...`` pin of the Cargo workspace's manifests
    (the root and its members), by repository URL."""

    root = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))
    manifests = [ROOT / "Cargo.toml"] + [
        ROOT / member / "Cargo.toml" for member in root["workspace"]["members"]
    ]
    pins: dict[str, set[str]] = {}

    def visit(table: object) -> None:
        if isinstance(table, dict):
            if isinstance(table.get("git"), str) and isinstance(table.get("rev"), str):
                pins.setdefault(table["git"], set()).add(table["rev"])
            for value in table.values():
                visit(value)

    for manifest in manifests:
        visit(tomllib.loads(manifest.read_text(encoding="utf-8")))
    return pins


def test_cargo_lock_resolves_each_git_repository_to_one_revision() -> None:
    """One source revision per git repository in Cargo.lock (two copies of a
    crate family, e.g. NinjaRS's ninjars / -graph / -positional / -symbolica
    at two revisions, would link two slot pools and two engines silently),
    and every manifest pin of that repository names that same revision, so a
    re-pin that misses one Cargo.toml line fails here."""

    lock = tomllib.loads((ROOT / "Cargo.lock").read_text(encoding="utf-8"))
    locked: dict[str, set[str]] = {}
    for package in lock["package"]:
        source = package.get("source", "")
        if source.startswith("git+"):
            url, _, commit = source.removeprefix("git+").partition("#")
            locked.setdefault(url.split("?")[0], set()).add(commit)
    assert locked, "no git source in Cargo.lock"
    several = {url: sorted(found) for url, found in locked.items() if len(found) > 1}
    assert not several, f"git repositories locked at several revisions: {several}"
    for url, revisions in _git_pins_of_workspace_manifests().items():
        assert url in locked, f"{url} is pinned in a manifest but not locked"
        (commit,) = locked[url]
        assert revisions == {commit}, (url, sorted(revisions), commit)
