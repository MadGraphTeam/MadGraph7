---
title: "Packaging contract"
nav_order: 4
parent: Development
---
<!-- SPDX-License-Identifier: 0BSD -->
# Packaging And Release Contract

This document is normative for standalone pyAmpliCol package builds and
publication.

## Canonical Build

- Distribution: `pyamplicol==1.0.4`, Python 3.11+, license `0BSD`.
- Backend: the in-tree PEP 517 wrapper delegates to pinned Maturin.
- Python extension: `pyamplicol._rusticol`, built from `rusticol-python` with
  `abi3-py311`.
- Native SDK: `rusticol-capi` links the Python-independent Rusticol core and
  must contain no PyO3, NumPy, Python symbols, or Python linker dependency.
- Version source: the static `[project].version` in `pyproject.toml`,
  `<MadGraph version>.<N>` (N = 1 ships with that MadGraph release, N >= 2 are
  standalone `pyamplicol-v<MG>.<N>` releases). Cargo only takes semver, so the
  Rust crates carry `<MadGraph version>` and the backend passes the Python
  version to Rust as `PYAMPLICOL_PACKAGE_VERSION`. `tools/release/sync_version.py`
  writes both. Installed Python obtains the version from distribution metadata.
- Rust resolution: the committed `Cargo.lock` is authoritative.

Release builds use a temporary allowlisted source overlay and an external
`CARGO_TARGET_DIR`. Opted-in contributor builds use a persistent
workspace-local cache under `.artifacts/dev-install`; neither mode rewrites
the source inputs.

## Native Build Identity

The native identity hashes the Rust/Cargo source closure, the pinned Rust and
Maturin toolchains, effective native Maturin settings, and the declarative
`tool.pyamplicol.native-build` contract. Python orchestration, distribution
metadata, documentation, reports, staging paths, provenance-only locks, and an
explicit inventory of wholly test-only Rust files are excluded. Candidate
versions use the first twelve digits of this same digest; there is no parallel
candidate fingerprint.

Rust files that mix production code with inline `#[cfg(test)]` modules remain
file-granular inputs. Avoiding that conservative invalidation requires moving
the tests into an explicitly audited test-only module; the identity code does
not attempt to parse or rewrite Rust source.

## Dependency Modes

Release mode reads `dependencies/release-lock.toml`. Every Python dependency is
an exact published version, Symbolica 3.0.3 and ufo-model-loader 1.0.1 among
them. The native build uses the committed `Cargo.lock`: SymJIT 2.28.5 and the
other crates.io crates with their checksums, and the Git crates (Symbolica with
Numerica and Graphica, NinjaRS, oneloopmaster, TIRust, and GammaLoop's Spenso
crates) at exact revisions; `dependencies/README.md` lists them. Editable,
floating, and candidate dependencies are forbidden.

Candidate mode is available only from a full source checkout. It reads the
repository-only contributor contract and produces explicitly non-publishable
artifacts. Contributor dependency setup and local candidate inputs are excluded
from release wheels and source distributions.

Release and candidate Cargo resolution are physically separate. A release
command must fail closed when exact published inputs are unavailable; it must
never fall back to contributor state.

## Runtime Physics Version And Format Floor

`RUNTIME_PHYSICS_SCHEMA_VERSION` (2) numbers the physics a runtime serves. It is
defined once per language, in `rust/crates/rusticol-core/src/lib.rs` and in
`src/pyamplicol/_internal/versions.py`, and is recorded in
`dependencies/release-lock.toml` (`abis.runtime_physics`). Raise it whenever
artifacts of earlier builds may hold values this build no longer serves.

Every reader compares it by equality, with the other format numbers and the
package version: the Python manifest reader, the Rust reader behind
`Runtime.load`, the C ABIs, and the recurrence bootstrap. An artifact written by
another build is refused, older or newer, with one sentence that names both
builds and asks to regenerate it. Prepared-model bundles (`.pyamplicol-model`)
carry the number too: a bundle without it, or with another value, is refused at
load and by generation, and recompiled with
`pyamplicol model compile SOURCE MODEL.pyamplicol-model`. Nothing is converted.

The compiled-model, counterterm-lowering, and loop-preparation caches key their
entries on the code identity (`_internal.versions.code_identity`): the digest of
the package's Python sources and of the data files they read to shape a result,
with the build-input digest of the loaded native module. An edit of any of them
is a cache miss. The loop-preparation key also carries the runtime physics
version.

## Shipped Prepared Models

Inside MadGraph7 neither the packs nor their metadata are tracked in Git. Each
MadGraph7 release attaches one archive, `pyamplicol-prepared-models.tar.gz`,
holding the metadata of every architecture pair and each distinct bundle once.
`tools/release/prepared_models_archive.py fetch` downloads the archive of the
matching release, else of the latest one, and writes the files into both
directories below; `unpack` does the same for a local archive, `pack` creates
one, and `regenerate` repeats the production described below on the current
host. The installer and CI validate fetched packs against the source tree and
regenerate them when they are stale. The release workflow attaches the archive
its wheels were built with.

Each store holds four pairs of one bundle and its metadata: `built-in-sm` and
`built-in-sm-heft`, for `x86_64` and `aarch64`.

- `src/pyamplicol/assets/prepared_models` is the package directory.
- `release_assets/prepared_models` is the source-only release store, outside the
  Python package.

A release build from a Git checkout requires exactly the README and the eight
pack files in the release store. The build overlay copies them over the package
directory, removes the store, and validates the result against the active
release lock. Missing, mixed, candidate, or stale packs are build errors; the
PEP 517 interface has no release bypass. The release store is deliberately
outside the native-build identity, so producing its packs cannot change the
runtime that produced them.

A pack is bound to its sources by:

- the runtime physics version, the compiled-model schema, the model-compiler
  version, the bundle schema, and the eager-kernel ABI;
- the digest of the built-in model's sources;
- in release mode, the model-compiler digest, which covers every module of
  `src/pyamplicol/models`, every module of `src/pyamplicol/_internal/physics`,
  and `src/pyamplicol/processes/core_syntax.py`;
- the Symbolica, SymJIT, and ufo-model-loader versions and serialization ABIs of
  the release lock.

An edit of any file of the model-compiler digest, a comment included, therefore
makes the packs stale: every release-mode build, `just dev-install` included,
fails until they are regenerated. Generation from a pack of another runtime
physics version stops with a typed `ModelError` and writes nothing.

The build backend reads the packs with the `models/prepared.py` of the source
tree being built, in an isolated environment: while a bundle is read, the two
absolute `pyamplicol` imports on that path resolve in the source tree, so
neither an installed pyAmpliCol nor the runtime dependencies are needed or
consulted.

To regenerate the packs, run
`tools/release/prepared_models_archive.py regenerate` (CI does this through the
`pyamplicol_prepared_models` action). Its dedicated backend entry
point creates a temporary release-version bootstrap wheel with the package
payloads and the release store removed. That wheel is explicitly marked
`publishable: false` and
`release_prepared_model_bootstrap: true`, requires an exact clean Git revision,
and is rejected by the ordinary release artifact audit. It exists only long
enough to run the architecture-local producer, which compiles both models into
portable JIT O2 bundles.

The metadata record `build_contract.mode = "release"` and the producing package
version. The producer version is provenance: a pack may be reused by a later
patch release when every identity above matches. The producer writes the packs
below `release_assets/prepared_models`; the packs are portable, so the pair
produced on one host is installed for both architectures. The
`pyamplicol-eager-portability.yml` workflow checks that packs produced on one
architecture work on the others. Regenerate the self-test artifacts of
`src/pyamplicol/assets/selftest*` in the same change when the runtime physics
version or their generation changes; `tools/release/prepare_selftest_fixture.py`
prepares the portable tree artifact.

## Wheel Contents

The wheel contains:

- the typed Python package and one native extension;
- model assets with their provenance and content manifest;
- packaged examples and
  Python/C11/C++17/Fortran 2008/Rust 2021 API templates;
- the self-test artifacts (a portable direct-JIT f64 tree, an electroweak
  virtual and a loop-induced process);
- license and third-party notice files;
- the target-specific Rusticol C ABI archive, C/C++ headers, Fortran module
  source, SDK configuration, and relative link metadata.

The installed SDK layout is:

```text
pyamplicol/_sdk/
  include/rusticol.h
  include/rusticol.hpp
  include/rusticol_virtual.h
  include/rusticol_virtual.hpp
  include/pyamplicol_umami_virtual_v1.h
  include/umami.h
  fortran/rusticol.f90
  fortran/rusticol_virtual.f90
  rust/rusticol.rs
  lib/librusticol_capi.a        (lib/librusticol_capi.a.xz in distribution wheels)
  config.py
  metadata.json
  link.json
```

The backend captures one static archive from Cargo JSON messages, validates the
complete C ABI, rejects non-relocatable link inputs, scans for Python-family
symbols, and records only target-appropriate system libraries/frameworks.
Distribution wheels (`pyamplicol.distribution-wheel=true`) ship the validated
archive xz-compressed; `metadata.json` names it and records the unpacked
archive's SHA-256 and size (`archive_compression`), `rusticol-config` unpacks
it on first use into the per-user cache (`$PYAMPLICOL_CACHE_DIR/sdk/` or the
platform cache) and checks it there, and the release audit (which requires the
compressed form for release wheels) unpacks it in memory for its scans and the
link probe.
`rusticol-config` exposes typed C/C++ flags, Fortran source, Rust linker flags,
and JSON metadata without a machine-specific build path.

Wheel audits permit only the `pyamplicol/` package, one `.dist-info/` directory,
and an optional platform repair directory. Standard wheel `RECORD` protects
installed-file integrity. Model and process-artifact digests remain scoped to
the package features that verify those payloads against accidental mutation.

## Source Distribution

One retained source distribution is the source of all release wheels. It must
build with `python -m pip install .` using the release-locked packages and
crates and contain:

- Python/Rust/build sources and lockfiles;
- schemas, tests, examples, user documentation, and release tooling;
- the README, licenses, and third-party notices.

The package paths in the retained sdist contain the validated release packs. The
`release_assets` store is absent, so building a wheel from that sdist validates and reuses
the canonical release payload without a second projection.

The sdist excludes dependency checkouts, contributor setup, local candidate
inputs, the release store, the development documentation, generated process outputs, build
products, caches, local environments, development histories, raw campaign
data, and rendered report PDFs.

`just sdist`, `just wheel-from-sdist`, and the PEP 517 hooks exercise the same
backend. The sdist audit checks required members and forbidden source-checkout
inputs before a wheel is retained.

## Validation Matrix

Release targets are:

- macOS 11 arm64, `cp311-abi3`;
- macOS 11 x86_64, `cp311-abi3`;
- manylinux 2.28 x86_64, `cp311-abi3`.

Each wheel receives the full installed-package deployment on CPython 3.11,
without Rust in the consumer environment. That deployment includes:

- `twine check` and platform/native-dependency audits;
- import, CLI, direct-JIT f64 self-test, and packaged-example checks;
- Python total/resolved runtime behavior with Symbolica imports blocked;
- C11, C++17, Fortran 2008, and Rust 2021 f64 driver compilation/execution,
  and the self-test's UMAMI provider built with its own Makefile and run
  (its matrix element equals the self-test total), first on an empty SDK
  cache and then on the warm one, plus two concurrent first uses of the cache;
- model-parameter card and direct UFO-parameter override behavior.

CPython 3.14 receives a focused abi3 installation, import, metadata, and
direct-runtime smoke test; it does not duplicate generation or the
multilanguage SDK deployment. The independent Fortran physics oracle runs as a
source-level release check. Performance campaigns are intentionally separate
from release CI.

Local entry points are:

```console
just source-gate
just test-deployment
just release-artifacts
just publish-dry-run
```

`publish-dry-run` validates ordinary package files and prints the upload command
without uploading anything.

## Publishing

The release inventory is exactly one source distribution and one wheel per
supported target. Publication never rebuilds these files.

The validated-artifact workflow is manually dispatched with read-only source
permissions. Every wheel is built from the one retained sdist. The manylinux
job also builds a comparison wheel from the checkout and requires the same
filename, version, tags and target; the macOS jobs build the sdist wheel only
(`--skip-checkout-wheel`): two native builds do not fit the six-hour job limit
on `macos-15-intel`, and the sdist wheel's own audit pins the same fields. A
separate manual publishing workflow downloads the successful validated inventory, verifies the expected platforms and non-candidate version,
and publishes through a protected TestPyPI or PyPI environment using OIDC
Trusted Publishing. Only that final job receives `id-token: write`.

Published releases reference one successful exact-source validated-artifact
workflow run. Uploading its retained files is a separate manual action and
never rebuilds them.
