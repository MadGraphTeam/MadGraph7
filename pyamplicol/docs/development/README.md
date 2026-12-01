---
title: Development
nav_order: 9
has_children: true
---
<!-- SPDX-License-Identifier: 0BSD -->
# Development

This directory contains the stable contracts and decisions that supplement the
source and tests:

- [`API_CONTRACT.md`](API_CONTRACT.md)
- [`CONFIG_CONTRACT.md`](CONFIG_CONTRACT.md)
- [`PACKAGING_CONTRACT.md`](PACKAGING_CONTRACT.md)
- [`PHYSICS_EXTRACTION_CONTRACT.md`](PHYSICS_EXTRACTION_CONTRACT.md)
- [`ARCHITECTURE_DECISIONS.md`](ARCHITECTURE_DECISIONS.md)
- [`ON_THE_FLY_MODE_ARCHITECTURE.md`](ON_THE_FLY_MODE_ARCHITECTURE.md)
- [`MODEL_ASSET_PROVENANCE.md`](MODEL_ASSET_PROVENANCE.md) and
  [`model-assets/`](model-assets/README.md)

The one-loop design notes:

- [`loop_v2/DESIGN.md`](https://github.com/MadGraphTeam/pyamplicol/blob/main/docs/development/loop_v2/DESIGN.md), the engine, and
  [`loop_v2/REQUIREMENTS_ADDENDUM.md`](loop_v2/REQUIREMENTS_ADDENDUM.md)
- [`LOOP_MODEL_IR.md`](LOOP_MODEL_IR.md), the preparation of a UFO source
- [`LOOP_SOURCE_COLOR_DATA.md`](LOOP_SOURCE_COLOR_DATA.md) and
  [`LOOP_RECTANGULAR_FFT.md`](LOOP_RECTANGULAR_FFT.md)
- [Loop flavour symmetry](loop-flavor-symmetry.md),
  [physical invariant bindings](LOOP_PHYSICAL_KINEMATICS.md), and
  [helicity-resolved virtuals](LOOP_RESOLVED_EXECUTION.md)

Current behavior is defined by the implementation, tests, and contracts above.
Feature plans, audit trails, and milestone ledgers are not maintained here.

## Linux source-test wheels

The contributor installer and `just source-runtime` build a host-compatible
Linux wheel for local tests, rather than claiming compatibility with an older
manylinux platform. They pass the backend setting
`--config-setting pyamplicol.host-wheel=true` to `python -m build --wheel`.
Published dependencies are unchanged. Normal release builds still target
`manylinux_2_28` and must run in the appropriate build environment; a host wheel
is not a substitute for the audited release artifact.

## Continuous integration

`.github/workflows/tests.yml` runs on pull requests, on pushes to `main`, and by
manual dispatch. A pull request runs every test of the suite except the
`loop_nightly` tier:

- `python-compatibility` and `source-contracts` run explicit file lists with
  pytest only, without Symbolica.
- `release-runtime` builds the published-dependency runtime and runs the files
  that need the C SDK, the installed wheel, or more than 12 GiB. It does not run
  on pushes to `main`.
- `loop-shard` (8 shards) and `loop-induced` run the loop tier,
  `(loop_fast or loop_physics) and not loop_nightly`.
- The second step of `loop-shard` is the **default tier**: every test without a
  loop marker in `tests/unit` and `tests/integration`, one process per file,
  except the files of `tools/ci/default_tier_excludes.txt`.
- `tir` checks the five crates that declare the `tir` feature without it.

The loop jobs need the `SYMBOLICA_LICENSE` secret, which GitHub does not pass to
pull requests from forks; there they skip, and `test-outcomes` fails.

`test-outcomes` closes the run (not on pushes). Each test job records the outcome
of every test it ran, and this job collects the suite and fails unless each
collected test was executed in some job or is named in
`tools/ci/test_outcomes_allowed.txt` with its reason. A skipped test counts as not
run. A test that fails is reported by its own job.

When `test-outcomes` names a test of your pull request:

- **A test without a loop marker in `tests/unit` or `tests/integration`** runs in
  the default tier already, unless its file is in
  `tools/ci/default_tier_excludes.txt`.
- **A loop test** needs a marker: `loop_fast` or `loop_physics`, or
  `loop_nightly` (which no job runs).
- **A file that cannot run on a shard** (it needs the C SDK, more than 12 GiB, or
  no license) goes into an explicit list of a job that can run it, and into
  `tools/ci/default_tier_excludes.txt` with the reason.
- **A test that cannot run in CI** (an opt-in acceptance run, a platform-only case)
  goes into `tools/ci/test_outcomes_allowed.txt` with its reason; for a skip, the
  exact reason the test records.

The `loop_nightly` tier runs in no CI job. Run it by hand before a release, with
the license and the reference models:

```console
PYTHONPATH=src .venv/bin/python -m pytest tests/unit tests/integration -m loop_nightly -q
```

The jobs use the pinned `just` of `dependencies/release-lock.toml` (1.46.0, also
the version to use locally: `cargo install just --locked --version 1.46.0`).
Ubuntu 24.04's package is too old for the `justfile`. The reference models of the
tests (UFOmodeldb's and MadGraph5_aMC 3.7.0's `loop_sm` and `sm`) are downloaded,
pinned by commit and SHA-256, by
`tools/ci/fetch_loop_reference_ufos.py OUTPUT --github-env FILE`, which also writes
the test variables that point at them.

## One-loop test suite

Loop tests carry one cost marker: `loop_fast` (unit and saved-control checks),
`loop_physics` (generation and provider-reference comparisons) or `loop_nightly`
(the longest generation and precision controls). Run
`PYTHON=.venv/bin/python just test-loop loop_fast` (or another marker expression)
after staging the native runtime, with `SYMBOLICA_LICENSE` set; the recipe selects
from `tests/unit`, and a few files of `tests/integration` carry loop markers too.
Without the license loop tests skip rather than abort, or fail with
`PYAMPLICOL_REQUIRE_SYMBOLICA_LICENSE=1` (the licensed CI jobs of
`.github/workflows/tests.yml`, whose loop tier also fails on a skipped loop test).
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
