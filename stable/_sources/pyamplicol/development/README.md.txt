---
title: Development
nav_order: 9
has_children: true
---
<!-- SPDX-License-Identifier: 0BSD -->
# Development

These pages are for contributors: the contracts and decisions that
supplement the source and the tests, the design records of the one-loop
engine, the measurement tools, and below, how to install pyAmpliCol from a
checkout, build its wheels and run its tests. The one-loop engine's design
record, `loop_v2/DESIGN.md`, is read
[in the repository](https://github.com/MadGraphTeam/pyamplicol/blob/main/docs/development/loop_v2/DESIGN.md).

Current behavior is defined by the implementation, the tests and these contracts.
Feature plans, audit trails, and milestone ledgers are not maintained here.

## Install from a checkout

### Contributor installation

The contributor recipes need [`just`](https://github.com/casey/just) at the
version `dependencies/release-lock.toml` pins
(`cargo install just --locked --version <that version>`); a distribution's own
package can be too old for the `justfile`.

`just dev-install` creates a repository-managed environment (`.venv`) with the
published Python dependencies of `pyproject.toml` and a release-mode native
build with the SymJIT pinned in `dependencies/README.md`. It does not use an
editable installation.

```sh
git clone https://github.com/MadGraphTeam/MadGraph7.git
cd MadGraph7/pyamplicol
python tools/release/prepared_models_archive.py fetch
just dev-install
PYTHON=.venv/bin/python just dev-test
```

On Nix or NixOS, run the same two commands inside `nix develop`; the shell
supplies Python, Rust, C/C++, Fortran, the build libraries and the
documentation and PDF tools.

A release-mode build records the Git revision it was built from, so in a
checkout with uncommitted or untracked files (or one nested inside another
Git repository) `just dev-install` stops before building and lists the first
offending paths. Commit the changes, or choose one of:

- `--allow-dirty` builds and stages the wheel from the checkout as it is. That
  wheel is marked non-publishable (`"publishable": false`,
  `"dirty_source_checkout": true` in its `_build_info.json`), records no source
  revision, and the release audits reject it. Without the installer, pass
  `--config-setting pyamplicol.allow-dirty=true` to `python -m build --wheel`;
  a source distribution always needs a clean revision.
- `--wheel-directory PATH` reuses an already built compatible release wheel.
- `--dependencies-only` installs the dependencies without building or staging
  pyAmpliCol, leaving the existing native runtime untouched.

`--no-build` skips the runtime dependencies and the project build. `just
dev-test` includes a fresh release build and therefore needs a clean
checkout; dirty edits can run focused Python tests against a staged
compatible runtime (for example one staged with `just dev-install
--allow-dirty`). `--loader-wheel PATH` selects a local `ufo-model-loader`
wheel for dependency development. The original AmpliCol and Reference FFT
repositories, optional profiling inputs, are installed on request:
`just dev-install --with-legacy-amplicol --with-reference-fft` (which also
installs the `fft-profiling` Python extra).

Source contributor builds and release builds have separate dependency
boundaries. The pinned-source dependency machinery of the past is kept
behind `--candidate`, but its pins are incompatible with the current tensor
implementation and it is not a working route; its candidate wheels are
non-publishable.

### Build a release wheel from a checkout

These commands build the platform wheel with the release tooling, install that
wheel alone in a fresh environment outside the repository, and run every
shipped one-loop example: the commands the release check runs.

The toolchain is the Rust of `rust-toolchain.toml`, a C/C++ compiler, `make`
and `m4`, `gfortran` for the Fortran SDK, `git`, and network access for the
locked Python and Cargo inputs. The checkout must be clean. On Linux x86-64
the release build runs in the pinned manylinux 2.28 image, as the release
workflow (`manylinux-wheel` in `.github/workflows/pyamplicol.yml`) does: the source
distribution first, then the wheel built from it (an audited `cp311-abi3`
wheel below the PyPI file limit granted to the project). The image digest and
the toolchain versions below are those of the workflow; take them from there
when they change.

```sh
git clone https://github.com/MadGraphTeam/MadGraph7.git
cd MadGraph7/pyamplicol
python tools/release/prepared_models_archive.py fetch
docker run --rm -v "$PWD:/io" -w /io -e PYAMPLICOL_BUILD_MODE=release \
  quay.io/pypa/manylinux_2_28_x86_64@sha256:b04887b645dde99b9e955aeae3ff4da414992d0bd88259f046295b56361c5614 \
  /bin/bash -euxo pipefail -c '
    git config --global --add safe.directory /io
    yum install -y gcc-c++ gcc-gfortran make
    curl --proto "=https" --tlsv1.2 -sSf -o /tmp/rustup-init \
      https://static.rust-lang.org/rustup/archive/1.28.2/x86_64-unknown-linux-gnu/rustup-init
    chmod +x /tmp/rustup-init
    /tmp/rustup-init -y --profile minimal --default-toolchain 1.99.1
    source "$HOME/.cargo/env"
    PY311=/opt/python/cp311-cp311/bin/python
    "$PY311" -m pip install "build>=1.2,<2" "maturin==1.15.0"
    "$PY311" tools/release/build_release_artifacts.py --sdist-only --output-dir dist/sdist
    "$PY311" tools/release/build_release_artifacts.py \
      --retained-sdist dist/sdist/pyamplicol-*.tar.gz --output-dir dist
  '
```

The build takes about an hour on a large host; the files in `dist/` belong to
the container's root user. On macOS, and on a Linux host that provides
`patchelf` and the toolchain above, run the two
`tools/release/build_release_artifacts.py` commands directly with
`PYAMPLICOL_BUILD_MODE=release` and a Python 3.11 that has `build` and
`maturin` installed.

Install the wheel alone in a fresh environment outside the repository; its
dependencies come from PyPI:

```sh
python3.11 -m venv ~/pyamplicol-wheel-venv
. ~/pyamplicol-wheel-venv/bin/activate
python -m pip install --upgrade pip
python -m pip install "$PWD"/dist/pyamplicol-*.whl
```

Then, from a directory outside the repository (with `SYMBOLICA_LICENSE`
exported if you hold a personal Symbolica license), check the installation
and run the one-loop examples:

```sh
mkdir -p ~/pyamplicol-run && cd ~/pyamplicol-run
python -c 'import pyamplicol; print(pyamplicol.__version__)'
pyamplicol self-test
pyamplicol examples copy ./pyamplicol-examples --force
cd pyamplicol-examples
make -C native loop
for example in loop_uux_ttxgg loop_uux_ddxepem loop_gg_zgg loop_gg_epemmpmm; do
  pyamplicol "${example}_generate.toml"
  pyamplicol check "${example}_generate.toml"
  pyamplicol "${example}_check.toml"
  pyamplicol "${example}_evaluate.toml"
  pyamplicol "${example}_profile.toml"
  python python/loop_walkthrough.py "${example}_generate.toml" --points 2 --regenerate \
    --native-client native/loop_client
done
```

The complex-mass examples (`loop_gg_epemmpmm`, `loop_uux_ddxepem`) take tens
of minutes each and need up to about 20 GiB of memory. On NixOS, the
manylinux wheels of the dependencies (NumPy) need `libstdc++.so.6` on the
loader path: use `nix-ld`, or export `LD_LIBRARY_PATH` with the GCC runtime
library directory.

## Checking an artifact for portability

`tools/loop_artifact_portability.py` checks an artifact for portability.
`scan` looks for absolute paths, user and host names in every file and
checks the target; `check` also evaluates the artifact and a moved copy in
fresh interpreters with other working, home and temporary directories, and
reports any generation that loading started:

```sh
python tools/loop_artifact_portability.py scan artifacts/gg_ttx_loop
python tools/loop_artifact_portability.py check artifacts/gg_ttx_loop \
  --process g_g_to_t_tbar --scratch scratch
```

To compare two machines, record values on one, copy the artifact and the
points, record them on the other, and compare the two records bitwise:

```sh
python tools/loop_artifact_portability.py points --legs 5 --count 2 \
  --out points.json
python tools/loop_artifact_portability.py evaluate artifacts/gg_ggg \
  --process g_g_to_g_g_g --points points.json --out here.json
# on the other machine, the same evaluate command with --out there.json
python tools/loop_artifact_portability.py compare here.json there.json
```

`evaluate` and `check` take `--arithmetic double-double`, or
`--arithmetic arbitrary --precision 32`, for one-loop processes.
`python tools/loop_artifact_portability.py --help` lists the other
subcommands, among them a check of the C interface of a tree-level artifact.

## Linux source-test wheels

The contributor installer and `just source-runtime` build a host-compatible
Linux wheel for local tests, rather than claiming compatibility with an older
manylinux platform. They pass the backend setting
`--config-setting pyamplicol.host-wheel=true` to `python -m build --wheel`.
Published dependencies are unchanged. Normal release builds still target
`manylinux_2_28` and must run in the appropriate build environment; a host wheel
is not a substitute for the audited release artifact.

## Continuous integration

pyAmpliCol's CI lives in the MadGraph7 repository, in
`.github/workflows/pyamplicol.yml` (every job runs inside `pyamplicol/`):

- A push to `main` or a manual dispatch runs every job: the lightweight API on
  Python 3.11-3.14, the source and release contracts, the installer and
  Symbolica library key, `release-runtime` (the published-dependency runtime,
  the native SDK, the Rust workspace tests and a light subset of the one-loop
  tests), the prepared-model archive, the release source preflight, the
  independent Fortran oracle, the sdist, and the manylinux and macOS wheels.
- A non-draft pull request always runs the light jobs. The first job,
  `changes`, decides whether it touches `pyamplicol/` or a file it depends on;
  only then do `release-runtime` and the manylinux wheel run. A pull request
  never builds the macOS wheels or collects the validated release artifacts.
- `release.yml` calls the workflow with `full_matrix` for the release-artifact
  jobs only; publishing goes through `.github/workflows/pyamplicol-publish.yml`.

The CI loop tests run with the package's own Symbolica library key, without
`SYMBOLICA_LICENSE`; `PYAMPLICOL_REQUIRE_SYMBOLICA_LICENSE=1` makes them fail
rather than skip if the key were refused. The UFO reference models are the ones
packaged in `src/pyamplicol/assets/models/ufo`.

CI runs only an explicit list of loop test files, without the `loop_nightly`
tier. Run the whole loop suite by hand before a release, with the license and
the reference models:

```sh
PYTHONPATH=src .venv/bin/python -m pytest tests/unit tests/integration -m "loop_fast or loop_physics or loop_nightly" -q
```

`tools/ci/fetch_loop_reference_ufos.py OUTPUT --github-env FILE` downloads the
reference models (UFOmodeldb's and MadGraph5_aMC 3.7.0's `loop_sm` and `sm`),
pinned by commit and SHA-256, and writes the test variables that point at them.

The jobs use the pinned `just` of `dependencies/release-lock.toml`, the version
to use locally too ([Contributor installation](#contributor-installation)).

## One-loop test suite

Loop tests carry one cost marker: `loop_fast` (unit and saved-control checks),
`loop_physics` (generation and provider-reference comparisons) or `loop_nightly`
(the longest generation and precision controls). Run
`PYTHON=.venv/bin/python just test-loop loop_fast` (or another marker expression)
after staging the native runtime, with `SYMBOLICA_LICENSE` set; the recipe selects
from `tests/unit`, and a few files of `tests/integration` carry loop markers too.
Without the license loop tests skip rather than abort, or fail with
`PYAMPLICOL_REQUIRE_SYMBOLICA_LICENSE=1`, as in CI.
`tests/conftest.py` resolves external inputs once: UFO models and MadGraph default
to the reference checkout or loop workspace and are overridden by its documented
`PYAMPLICOL_*` variables, saved controls come from `PYAMPLICOL_LOOP_SAVED_FIXTURES`
(default `<workspace>/fixtures`), and provider references are the committed
`tests/fixtures/loop/*.json`. A loop test whose input is missing fails.

Profiling only: `PYAMPLICOL_LOOP_STAGE_MEMORY` (any value) makes the native
counterterm-DAG builder print the process's resident and peak memory after
each stage and then reset the peak (`/proc/self/clear_refs`), so a run that
records its peak RSS (`tools/loop_v2_generate.py`) must not set it.

## Optimized loop native builds

For long loop generation/validation runs, build the extension and loop SDK
libraries optimized, rather than with the unoptimized Cargo dev profile:
`tools/developer/build_loop_native.py build NEW_DIR` (Cargo `release`, 16
codegen units, no cross-crate LTO unless `CARGO_PROFILE_RELEASE_*` say
otherwise; digest, revision, profile, `RUSTFLAGS` and whether the tree was dirty
are recorded in `NEW_DIR/build-info.json`), then
`tools/developer/build_loop_native.py stage NEW_DIR` into a checkout whose
native build-input digest matches. Cargo builds into a private target directory
(`--target-dir`; by default `cargo-loop-native-<profile>` next to a set
`CARGO_TARGET_DIR`, never the shared one itself), so concurrent dev builds of
other checkouts neither block the build nor replace its `release/` outputs.

## In this section


<!-- Page hierarchy for the MadGraph7 (Sphinx) documentation. -->
```{toctree}
:maxdepth: 1

API_CONTRACT
CONFIG_CONTRACT
ARCHITECTURE_DECISIONS
PACKAGING_CONTRACT
PHYSICS_EXTRACTION_CONTRACT
MODEL_ASSET_PROVENANCE
model-assets/README
ON_THE_FLY_MODE_ARCHITECTURE
one-loop-internals
loop_v2/REQUIREMENTS_ADDENDUM
LOOP_MODEL_IR
LOOP_SOURCE_COLOR_DATA
LOOP_RECTANGULAR_FFT
loop-flavor-symmetry
LOOP_PHYSICAL_KINEMATICS
LOOP_RESOLVED_EXECUTION
locked-core-development-install
recurrence-export-tests
```
