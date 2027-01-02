# SPDX-License-Identifier: 0BSD
"""Build, validate, and stage Rusticol's native SDK."""

from __future__ import annotations

import filecmp
import hashlib
import json
import lzma
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from native_build_identity import load_native_build_contract

SDK_SOURCES = (
    ("rust/crates/rusticol-capi/include/rusticol.h", "include/rusticol.h"),
    ("rust/crates/rusticol-capi/include/rusticol.hpp", "include/rusticol.hpp"),
    ("rust/crates/rusticol-capi/fortran/rusticol.f90", "fortran/rusticol.f90"),
    (
        "rust/loop-reduction/sdk/include/rusticol_virtual.h",
        "include/rusticol_virtual.h",
    ),
    (
        "rust/loop-reduction/sdk/include/rusticol_virtual.hpp",
        "include/rusticol_virtual.hpp",
    ),
    (
        "rust/loop-reduction/sdk/fortran/rusticol_virtual.f90",
        "fortran/rusticol_virtual.f90",
    ),
    (
        "rust/loop-reduction/sdk/umami/pyamplicol_umami_virtual_v1.h",
        "include/pyamplicol_umami_virtual_v1.h",
    ),
    (
        "rust/loop-reduction/sdk/umami/pyamplicol_umami_virtual_v1.c",
        "umami/pyamplicol_umami_virtual_v1.c",
    ),
    ("src/pyamplicol/assets/api_templates/umami/umami.h", "include/umami.h"),
    ("src/pyamplicol/assets/api_templates/umami/UMAMI_LICENSE", "umami/UMAMI_LICENSE"),
)
RUST_SDK_SOURCE = "src/pyamplicol/_sdk/rust/rusticol.rs"
# Distribution wheels ship the static archive xz-compressed (USER 2026-11-07:
# wheel size); rusticol-config unpacks it on first use into the user cache.
ARCHIVE_COMPRESSION = "xz"
ARCHIVE_XZ_PRESET = 9
RUST_SDK_WORKSPACE_MEMBER = "rust/crates/rusticol-capi"
# The tree-only archive (rusticol-config --tree): the C API without its default
# `loop` feature, so no loop SDK, Symbolica or library key is linked.
TREE_ARCHIVE_FEATURES = ("--no-default-features",)
TREE_ARCHIVE_ABSENT_EXPORTS = frozenset({"rusticol_runtime_set_options"})
TREE_ARCHIVE_FORBIDDEN_MEMBERS = (
    "symbolica",
    "oneloop",
    "spenso",
    "idenso",
    "feynkit",
    "ninjars",
    "gmp_mpfr",
    "rusticol_loop",
)
NATIVE_MARKER = "native-static-libs:"
_UNDEFINED_SYMBOL_TYPES = frozenset("UuWwVv")
FORBIDDEN_UNDEFINED_SYMBOL_PREFIXES = (
    "pyobject",
    "pyexc_",
    "pygilstate",
    "pyerr_",
    "pylong_",
    "pyunicode_",
    "pymem_",
    "pytype_",
    "pytuple_",
    "pylist_",
    "pydict_",
    "pymodule_",
    "pyimport_",
    "pybytes_",
    "pycapsule_",
    "pyfloat_",
    "pybool_",
    "pythread_",
    "py_",
    "python",
    "libpython",
    "pyo3",
    "numpy",
)
FORBIDDEN_BINARY_MARKERS = (
    b"/opt/homebrew",
    b"/opt/local",
    b"/site-packages/",
    b"/.venv/",
    b"/venv/",
    b"PREPARE_STANDALONE_PYAMPLICOL",
    b"/pyAmpliCol/pyAmpliCol",
)
COMMON_LIBRARIES = {
    "c",
    "dl",
    "m",
    "pthread",
    "resolv",
    "rt",
    "util",
}
MACOS_LIBRARIES = COMMON_LIBRARIES | {"System", "gcc_s", "iconv"}
LINUX_LIBRARIES = COMMON_LIBRARIES | {"gcc_s"}
MACOS_FRAMEWORKS = {
    "CoreFoundation",
    "IOKit",
    "Security",
    "SystemConfiguration",
}


def _host_target(root: Path) -> str:
    completed = subprocess.run(
        ["rustc", "-vV"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    for line in completed.stdout.splitlines():
        if line.startswith("host: "):
            return line.removeprefix("host: ").strip()
    raise RuntimeError("rustc -vV did not report a host target")


def _requested_target(host: str) -> str:
    requested = (
        os.environ.get("CARGO_BUILD_TARGET")
        or os.environ.get("MATURIN_BUILD_TARGET")
        or host
    )
    if requested != host:
        raise RuntimeError(
            "the native SDK bootstrap does not permit cross-target builds: "
            f"host={host}, requested={requested}"
        )
    return requested


def _cargo_messages(stdout: str) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    for line in stdout.splitlines():
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as error:
            raise RuntimeError(
                f"cargo emitted non-JSON output before SDK validation: {line}"
            ) from error
        if not isinstance(payload, dict):
            raise RuntimeError("cargo JSON messages must be objects")
        messages.append(payload)
    return messages


def _cargo_fetch(root: Path, target_dir: Path, target: str) -> None:
    completed = subprocess.run(
        ["cargo", "fetch", "--locked", "--target", target],
        cwd=root,
        env=dict(os.environ, CARGO_TARGET_DIR=str(target_dir)),
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        diagnostics = completed.stderr.strip() or completed.stdout.strip()
        detail = f"\n{diagnostics}" if diagnostics else ""
        raise RuntimeError(
            f"cargo fetch failed with exit code {completed.returncode}{detail}"
        )


def _subprocess_excerpt(*streams: str, lines: int = 120) -> str:
    output = "\n".join(stream.strip() for stream in streams if stream.strip())
    if not output:
        return ""
    return "\n".join(output.splitlines()[-lines:])


def _static_library(messages: list[dict[str, Any]]) -> Path:
    candidates: list[Path] = []
    for message in messages:
        if message.get("reason") != "compiler-artifact":
            continue
        target = message.get("target")
        if not isinstance(target, dict) or target.get("name") != "rusticol_capi":
            continue
        for filename in message.get("filenames", []):
            path = Path(str(filename))
            if path.suffix in {".a", ".lib"}:
                candidates.append(path)
    unique = sorted(set(candidates))
    if len(unique) != 1:
        raise RuntimeError(
            "expected one rusticol-capi static archive, found "
            + ", ".join(map(str, unique))
        )
    return unique[0]


def _native_tokens(stderr: str) -> list[str]:
    matches = [
        line.split(NATIVE_MARKER, 1)[1].strip()
        for line in stderr.splitlines()
        if NATIVE_MARKER in line
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"expected one rustc native-static-libs diagnostic, found {len(matches)}"
        )
    return shlex.split(matches[0])


def _typed_link_arguments(tokens: list[str], target: str) -> dict[str, Any]:
    """Classify rustc's native link requirements."""

    libraries = MACOS_LIBRARIES if "apple-darwin" in target else LINUX_LIBRARIES
    result: dict[str, Any] = {
        "schema_version": 1,
        "target": target,
        "system_libraries": [],
        "frameworks": [],
    }
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token == "-framework":
            if "apple-darwin" not in target or index + 1 >= len(tokens):
                raise RuntimeError(f"invalid native framework token: {token}")
            framework = tokens[index + 1]
            if framework not in MACOS_FRAMEWORKS:
                raise RuntimeError(f"native framework is not allowlisted: {framework}")
            if framework not in result["frameworks"]:
                result["frameworks"].append(framework)
            index += 2
            continue
        if token.startswith("-l") and len(token) > 2:
            library = token[2:]
            if library not in libraries:
                raise RuntimeError(
                    f"native system library is not allowlisted: {library}"
                )
            # rustc may repeat native libraries contributed by more than one
            # crate. Dynamic system libraries do not need repeated linker
            # entries, so retain their first occurrence and its ordering.
            if library not in result["system_libraries"]:
                result["system_libraries"].append(library)
            index += 1
            continue
        if (
            token.startswith(("-L", "-Wl,"))
            or "rpath" in token.lower()
            or Path(token).is_absolute()
        ):
            raise RuntimeError(f"non-relocatable native link token: {token}")
        raise RuntimeError(f"unsupported native link token: {token}")
    return result


def _stripped_archive(archive: Path, destination: Path, target: str) -> Path:
    """Copy the archive without debug info, LLVM bitcode or unneeded symbols.

    The ``sdk`` profile compiles every crate without LTO bitcode, but the
    precompiled Rust standard library carries bitcode and line tables, and
    every object keeps local symbols that no relocation references. None of
    them is used by a C, C++, Fortran or Rust linker; global symbols and the
    symbols relocations need stay (``strip --strip-unneeded``). GNU strip does
    it on ELF targets; Apple's strip trails Rust's LLVM (see
    ``_scan_archive_symbols``), so the macOS archive is shipped as built.
    """

    destination.parent.mkdir(parents=True, exist_ok=True)
    if "apple-darwin" in target:
        shutil.copy2(archive, destination)
        return destination
    command = [
        "strip",
        "--strip-unneeded",
        "--remove-section=.llvmbc",
        "--remove-section=.llvmcmd",
        "--enable-deterministic-archives",
        "-o",
        str(destination),
        str(archive),
    ]
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip()
        raise RuntimeError(f"stripping the Rusticol static archive failed: {detail}")
    return destination


def _scan_archive(path: Path) -> None:
    """Reject embedded host paths that would make the SDK non-relocatable.

    Python linkage is checked authoritatively by the undefined-symbol scan and
    the standalone C link probe. Searching arbitrary compressed archive bytes
    for short text such as ``pyo3`` produces ordinary random false positives.
    """

    archive_bytes = path.read_bytes()
    lowered_archive = archive_bytes.lower()
    for binary_marker in FORBIDDEN_BINARY_MARKERS:
        if binary_marker.lower() in lowered_archive:
            raise RuntimeError(
                "Rusticol static archive embeds a non-relocatable path marker: "
                f"{binary_marker.decode(errors='replace')}"
            )


def _scan_archive_symbols(path: Path) -> bool:
    """Inspect undefined symbols when a compatible object reader is available.

    LLVM's ``nm`` (``llvm-nm``, and Apple's ``nm``, which is LLVM's) lists the
    symbols of an object's embedded LLVM bitcode instead of its native symbol
    table, and the precompiled Rust standard library embeds bitcode that a
    reader older than Rust's LLVM cannot parse (the macOS archive ships as
    built, see :func:`_stripped_archive`). Each ``nm`` therefore first reads
    the native table (``--no-llvm-bc``) and, if it does not know that option,
    runs without it. Returning ``False`` when no ``nm`` reads the archive
    delegates the authoritative check to :func:`_validate_archive_linkage`; a
    successfully parsed table is still checked for forbidden Python
    dependencies here.
    """

    candidates: list[str] = []
    for candidate in (
        os.environ.get("LLVM_NM"),
        shutil.which("llvm-nm"),
        shutil.which("nm"),
    ):
        if candidate and candidate not in candidates:
            candidates.append(candidate)

    for nm in candidates:
        for native_table in (("--no-llvm-bc",), ()):
            completed = subprocess.run(
                [nm, *native_table, "-u", str(path)],
                check=False,
                capture_output=True,
                text=True,
            )
            forbidden: list[str] = []
            for line in completed.stdout.splitlines():
                fields = line.split()
                if not fields or line.endswith(":"):
                    continue
                # ``[value] type name``; for ``-u`` on Mach-O, Darwin's nm
                # prints the bare name of each undefined symbol.
                if len(fields) >= 2 and fields[-2] not in _UNDEFINED_SYMBOL_TYPES:
                    continue
                symbol = fields[-1]
                # Mach-O names carry one more leading underscore.
                normalized = symbol.lstrip("_").lower()
                if normalized.startswith(FORBIDDEN_UNDEFINED_SYMBOL_PREFIXES):
                    forbidden.append(symbol)
            if forbidden:
                raise RuntimeError(
                    "Rusticol static archive has undefined Python/PyO3/NumPy "
                    "symbols: " + ", ".join(sorted(set(forbidden)))
                )
            if completed.returncode == 0:
                return True
    return False


def _native_c_compiler(target: str) -> list[str]:
    configured = os.environ.get("CC")
    if configured:
        command = shlex.split(configured)
        if command:
            return command
    names = ("clang", "cc") if "apple-darwin" in target else ("cc", "clang")
    for name in names:
        compiler = shutil.which(name)
        if compiler:
            return [compiler]
    raise RuntimeError("a C compiler is required to validate the Rusticol SDK")


def _c_api_exports(
    header: Path, required_abi: str = "rusticol_abi_version"
) -> tuple[str, ...]:
    exports = tuple(
        dict.fromkeys(
            re.findall(
                r"\b(rusticol_[a-z0-9_]+)\s*\(",
                header.read_text(encoding="utf-8"),
            )
        )
    )
    if not exports or required_abi not in exports:
        raise RuntimeError(
            f"Rusticol C header declares no complete public ABI: {header}"
        )
    return exports


def _native_link_flags(link: Mapping[str, Any], target: str) -> list[str]:
    if link.get("target") != target:
        raise RuntimeError("Rusticol native link metadata targets the wrong platform")
    flags: list[str] = []
    # rusticol-config --libs's section garbage collection (rusticol_config.
    # section_gc_flags): the probe links as consumers do.
    if "apple-darwin" in target:
        flags.append("-Wl,-dead_strip")
    elif "-linux-" in target:
        flags.append("-Wl,--gc-sections")
    libraries = link.get("system_libraries")
    frameworks = link.get("frameworks")
    if not isinstance(libraries, list) or not all(
        isinstance(item, str) for item in libraries
    ):
        raise RuntimeError("Rusticol native system-library metadata is invalid")
    if not isinstance(frameworks, list) or not all(
        isinstance(item, str) for item in frameworks
    ):
        raise RuntimeError("Rusticol native framework metadata is invalid")
    flags.extend(f"-l{library}" for library in libraries)
    for framework in frameworks:
        flags.extend(("-framework", framework))
    return flags


def _validate_archive_linkage(
    archive: Path,
    *,
    header: Path,
    link: Mapping[str, Any],
    target: str,
    virtual_header: Path | None = None,
    absent: frozenset[str] = frozenset(),
) -> None:
    """Link and execute a probe that references every declared C ABI export
    (but ``absent``)."""

    exports = tuple(name for name in _c_api_exports(header) if name not in absent)
    includes = '#include "rusticol.h"'
    version_check = "rusticol_abi_version() == RUSTICOL_ABI_VERSION"
    if virtual_header is not None:
        exports += _c_api_exports(virtual_header, "rusticol_virtual_abi_version")
        includes += '\n#include "rusticol_virtual.h"'
        version_check += " && rusticol_virtual_abi_version() == 2u"
    entries = ",\n".join(f"    (rusticol_probe_fn){name}" for name in exports)
    source = f"""\
#include <stdint.h>
{includes}

typedef void (*rusticol_probe_fn)(void);
static rusticol_probe_fn volatile rusticol_api[] = {{
{entries}
}};

int main(void) {{
    return ({version_check}) && rusticol_api[0] != 0 ? 0 : 1;
}}
"""
    with tempfile.TemporaryDirectory(prefix="pyamplicol-sdk-link-") as temporary:
        directory = Path(temporary)
        probe_source = directory / "probe.c"
        probe_binary = directory / "probe"
        probe_source.write_text(source, encoding="utf-8")
        command = [
            *_native_c_compiler(target),
            "-std=c11",
            "-O0",
            "-I",
            str(header.parent),
            *(["-I", str(virtual_header.parent)] if virtual_header is not None else []),
            str(probe_source),
            str(archive),
            *_native_link_flags(link, target),
            "-o",
            str(probe_binary),
        ]
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout).strip()
            suffix = f": {detail}" if detail else ""
            raise RuntimeError(
                "Rusticol static archive failed the complete C ABI link probe" + suffix
            )
        completed = subprocess.run(
            [str(probe_binary)],
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout).strip()
            suffix = f": {detail}" if detail else ""
            raise RuntimeError(
                "Rusticol static archive failed the C ABI execution probe" + suffix
            )


def _check_tree_archive_members(archive: Path) -> None:
    """Refuse a tree-only archive that carries loop or Symbolica objects."""

    completed = subprocess.run(
        ["ar", "t", str(archive)], check=False, capture_output=True, text=True
    )
    if completed.returncode != 0:
        raise RuntimeError(f"could not list the tree-only archive: {completed.stderr}")
    forbidden = sorted(
        name
        for name in completed.stdout.split()
        if name.lower().startswith(TREE_ARCHIVE_FORBIDDEN_MEMBERS)
    )
    if forbidden:
        raise RuntimeError(
            "the tree-only Rusticol archive links loop or Symbolica objects: "
            + ", ".join(forbidden[:8])
        )


def _cargo_archive(
    root: Path,
    environment: Mapping[str, str],
    sdk_contract: Mapping[str, Any],
    target: str,
    features: Sequence[str] = (),
) -> tuple[Path, dict[str, Any]]:
    """Build one static archive of the SDK package; return it and its link needs."""

    profile = str(sdk_contract["profile"])
    profile_arguments = (
        ["--release"] if profile == "release" else ["--profile", profile]
    )
    completed = subprocess.run(
        [
            "cargo",
            "rustc",
            "--locked",
            "--offline",
            *profile_arguments,
            "--package",
            str(sdk_contract["package"]),
            *features,
            "--target",
            target,
            "--message-format=json-render-diagnostics",
            "--",
            "--print",
            "native-static-libs",
            *[str(value) for value in sdk_contract["rustc-codegen-arguments"]],
        ],
        cwd=root,
        env=dict(environment),
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        detail = _subprocess_excerpt(completed.stdout, completed.stderr)
        suffix = f"\n{detail}" if detail else ""
        raise RuntimeError(
            "Rusticol C SDK cargo build failed with exit code "
            f"{completed.returncode}{suffix}"
        )
    messages = _cargo_messages(completed.stdout)
    archive = _static_library(messages)
    if not archive.is_file():
        raise RuntimeError(f"cargo reported a missing static archive: {archive}")
    return archive, _typed_link_arguments(_native_tokens(completed.stderr), target)


def _compressed_archive(archive: Path, destination: Path) -> dict[str, Any]:
    """Write ``archive`` xz-compressed to ``destination``; return its record.

    The record (``metadata.json``'s ``archive_compression``) holds the SHA-256
    and size of the uncompressed archive, which rusticol-config checks after
    unpacking. The written file is decompressed once here and checked too.
    """

    digest = hashlib.sha256()
    size = 0
    with (
        archive.open("rb") as source,
        lzma.open(
            destination,
            "wb",
            format=lzma.FORMAT_XZ,
            check=lzma.CHECK_CRC64,
            preset=ARCHIVE_XZ_PRESET,
        ) as output,
    ):
        while chunk := source.read(1 << 20):
            digest.update(chunk)
            size += len(chunk)
            output.write(chunk)
    record = {"format": ARCHIVE_COMPRESSION, "sha256": digest.hexdigest(), "size": size}
    check = hashlib.sha256()
    unpacked = 0
    with lzma.open(destination, "rb", format=lzma.FORMAT_XZ) as stream:
        while chunk := stream.read(1 << 20):
            check.update(chunk)
            unpacked += len(chunk)
    if unpacked != size or check.hexdigest() != record["sha256"]:
        raise RuntimeError("the xz-compressed Rusticol archive does not round-trip")
    return record


def _package_version(root: Path) -> str:
    candidate = root / "src" / "pyamplicol" / "_build_info.json"
    if candidate.is_file():
        payload = json.loads(candidate.read_text(encoding="utf-8"))
        version = payload.get("version")
        if isinstance(version, str) and version:
            return version
        raise RuntimeError("candidate build information has no package version")
    with (root / "pyproject.toml").open("rb") as stream:
        payload = tomllib.load(stream)
    version = payload.get("project", {}).get("version")
    if not isinstance(version, str) or not version:
        raise RuntimeError("pyproject.toml has no package version")
    return version


def _ensure_sdk_workspace_member(root: Path) -> None:
    """Restore the SDK crate that Maturin prunes from unpacked sdists."""

    path = root / "Cargo.toml"
    text = path.read_text(encoding="utf-8")
    try:
        members = tomllib.loads(text)["workspace"]["members"]
    except (KeyError, TypeError, tomllib.TOMLDecodeError) as error:
        raise RuntimeError("Cargo workspace member inventory is invalid") from error
    if not isinstance(members, list) or not all(
        isinstance(member, str) for member in members
    ):
        raise RuntimeError("Cargo workspace member inventory is invalid")
    if RUST_SDK_WORKSPACE_MEMBER in members:
        return
    # Maturin keeps only the members its own build needs; whatever it kept
    # stays, and the SDK crate (shipped in the sdist) is appended.
    if not (root / RUST_SDK_WORKSPACE_MEMBER / "Cargo.toml").is_file():
        raise RuntimeError("Cargo workspace does not contain the Rusticol C SDK")
    restored = [*members, RUST_SDK_WORKSPACE_MEMBER]

    workspace = re.search(
        r"(?ms)^\[workspace\]\s*\n(?P<body>.*?)(?=^\[|\Z)",
        text,
    )
    if workspace is None:
        raise RuntimeError("Cargo workspace member inventory is invalid")
    body = workspace.group("body")
    listing = "[" + ", ".join(json.dumps(member) for member in restored) + "]"
    updated_body, count = re.subn(
        r"(?ms)^(members\s*=\s*)\[.*?\]",
        lambda match: match.group(1) + listing,
        body,
        count=1,
    )
    if count != 1:
        raise RuntimeError("Cargo workspace member inventory is invalid")
    path.write_text(
        text[: workspace.start("body")] + updated_body + text[workspace.end("body") :],
        encoding="utf-8",
    )


def _stage_archive(
    archive: Path, library: Path, compress: bool
) -> tuple[Path, dict[str, Any] | None]:
    """Copy ``archive`` to ``library``, xz-compressed when ``compress``."""

    if not compress:
        shutil.copy(archive, library)
        return library, None
    library = library.with_name(f"{library.name}.{ARCHIVE_COMPRESSION}")
    return library, _compressed_archive(archive, library)


def _update_staging(fresh: Path, staging: Path) -> None:
    """Make ``staging`` hold exactly the files of ``fresh`` and remove ``fresh``.

    The Python extension's build script copies the staging into Cargo's
    OUT_DIR and reruns when a staged file is newer than its last run
    (``rerun-if-changed``). Files whose bytes did not change therefore keep
    their modification time, so an unchanged rebuild does not rerun the script
    and relink the extension; changed and new files are moved in with the
    fresh modification time they were written with.
    """

    if staging.exists() and any(
        path.is_symlink() or not (path.is_dir() or path.is_file())
        for path in staging.rglob("*")
    ):
        shutil.rmtree(staging)
    if not staging.exists():
        fresh.rename(staging)
        return
    for current in sorted(staging.rglob("*"), reverse=True):
        replacement = fresh / current.relative_to(staging)
        kept = replacement.is_dir() if current.is_dir() else replacement.is_file()
        if kept:
            continue
        if current.is_dir():
            shutil.rmtree(current)
        else:
            current.unlink()
    for path in sorted(fresh.rglob("*")):
        destination = staging / path.relative_to(fresh)
        if path.is_dir():
            destination.mkdir(exist_ok=True)
        elif not (
            destination.is_file() and filecmp.cmp(path, destination, shallow=False)
        ):
            os.replace(path, destination)
    shutil.rmtree(fresh)


def build_sdk(
    root: Path,
    target_dir: Path,
    *,
    compress_archive: bool = False,
) -> Path:
    """Build the C SDK's static archive (GMP, MPFR and MPC included).

    With ``compress_archive`` the validated static archive ships as
    ``lib/<archive>.xz`` (distribution wheels); metadata.json names it and
    records the unpacked archive's SHA-256 and size.
    """

    _ensure_sdk_workspace_member(root)
    host = _host_target(root)
    target = _requested_target(host)
    sdk_contract = load_native_build_contract(root)["sdk"]
    environment = dict(os.environ, CARGO_TARGET_DIR=str(target_dir))
    _cargo_fetch(root, target_dir, target)
    header = root / "rust/crates/rusticol-capi/include/rusticol.h"
    # Both builds uplift the same file name, so each is copied away at once.
    tree_archive, tree_link = _cargo_archive(
        root, environment, sdk_contract, target, TREE_ARCHIVE_FEATURES
    )
    tree_archive = _stripped_archive(
        tree_archive,
        target_dir.parent
        / "sdk-archive"
        / tree_archive.name.replace("rusticol_capi", "rusticol_capi_tree"),
        target,
    )
    archive, link = _cargo_archive(root, environment, sdk_contract, target)
    archive = _stripped_archive(
        archive, target_dir.parent / "sdk-archive" / archive.name, target
    )
    _scan_archive(archive)
    _scan_archive_symbols(archive)
    _validate_archive_linkage(
        archive,
        header=header,
        virtual_header=root / "rust/loop-reduction/sdk/include/rusticol_virtual.h",
        link=link,
        target=target,
    )
    _scan_archive(tree_archive)
    _scan_archive_symbols(tree_archive)
    _check_tree_archive_members(tree_archive)
    if not (
        set(tree_link["system_libraries"]) <= set(link["system_libraries"])
        and set(tree_link["frameworks"]) <= set(link["frameworks"])
    ):
        raise RuntimeError("the tree-only archive needs native libraries the SDK lacks")
    _validate_archive_linkage(
        tree_archive,
        header=header,
        link=link,
        target=target,
        absent=TREE_ARCHIVE_ABSENT_EXPORTS,
    )

    staging = target_dir.parent / "wheel-data" / "_sdk"
    if staging.is_symlink() or (staging.exists() and not staging.is_dir()):
        raise RuntimeError(f"Rusticol SDK staging path is unsafe: {staging}")
    # Written beside the staging, then moved in file by file (_update_staging).
    fresh = staging.with_name("_sdk.next")
    if fresh.is_symlink() or (fresh.exists() and not fresh.is_dir()):
        raise RuntimeError(f"Rusticol SDK staging path is unsafe: {fresh}")
    if fresh.exists():
        shutil.rmtree(fresh)
    rust_source = root / RUST_SDK_SOURCE
    if not rust_source.is_file():
        raise RuntimeError(f"missing Rusticol SDK source: {rust_source}")
    for source_name, destination_name in SDK_SOURCES:
        source = root / source_name
        if not source.is_file():
            raise RuntimeError(f"missing Rusticol SDK source: {source}")
        destination = fresh / destination_name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(source, destination)

    archive_name = (
        "rusticol_capi.lib" if archive.suffix == ".lib" else "librusticol_capi.a"
    )
    tree_archive_name = archive_name.replace("rusticol_capi", "rusticol_capi_tree")
    (fresh / "lib").mkdir(parents=True, exist_ok=True)
    library, compression = _stage_archive(
        archive, fresh / "lib" / archive_name, compress_archive
    )
    tree_library, tree_compression = _stage_archive(
        tree_archive, fresh / "lib" / tree_archive_name, compress_archive
    )
    (fresh / "link.json").write_text(
        json.dumps(link, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    metadata: dict[str, Any] = {
        "schema_version": 1,
        "abi_version": 1,
        "version": _package_version(root),
        "target": target,
        "archive": f"lib/{library.name}",
        "tree_archive": f"lib/{tree_library.name}",
        "rust_source": "rust/rusticol.rs",
    }
    if compression is not None:
        metadata["archive_compression"] = compression
    if tree_compression is not None:
        metadata["tree_archive_compression"] = tree_compression
    (fresh / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _update_staging(fresh, staging)
    return staging
