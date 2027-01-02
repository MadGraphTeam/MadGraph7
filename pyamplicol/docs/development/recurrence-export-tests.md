---
title: "Recurrence export: tests and golden vectors"
parent: Development
nav_order: 19
description: "How the golden vectors of the recurrence export are regenerated, and the consumer parity tests."
---
<!-- SPDX-License-Identifier: 0BSD -->
# Recurrence export: tests and golden vectors

The format is described in
[Recurrence export format](../reference/recurrence-export.md); this page is
for maintainers of the export.

## Golden vectors

The Rust test
`recurrence_export_golden_vectors_pin_the_arithmetic_features` replays every
case from the fixture's own inputs through the export interpreter. A differing
bit fails with "the arithmetic changed: bump the feature version and
regenerate". A new template, source family, orientation, or instruction kind
cannot be added without new cases: the generator enumerates them exhaustively.
The fixture is keyed by its `arithmetic_features`, `batched-f64.v1` and
`weyl-energy-sign-helicity.v1` of
[Required features](../reference/recurrence-export.md#required-features)
(`BATCHED_F64_FEATURE` and `WEYL_ENERGY_SIGN_HELICITY_FEATURE` in
`rust/crates/rusticol-core/src/engine/recurrence_export.rs`). An intrinsic's
cases are named by its versioned template name, which a change of its formula
bumps. After bumping a feature version, regenerate the vectors with:

```sh
cargo test -p rusticol-core --lib regenerate_recurrence_export_golden_vectors -- --ignored
```

The generator refuses to change an existing case while the features are
unchanged; it may add cases. External runners can replay the same fixture to
check their implementation.

## Consumer parity tests

The Rust export interpreter applies the reader rule first: it refuses an
export whose `required_features` lists a feature it does not implement
(`recurrence_export_reader_refuses_unknown_features`). Its test covers every stored process, alias, and
process-group member when `RUSTICOL_RECURRENCE_ARTIFACT` names a generated
artifact, or a list of artifacts separated like `PATH` (`:` on Unix). It also
reconstructs member programs from their representative references before
comparing every color and helicity bit for bit. Set
`RUSTICOL_RECURRENCE_PROCESSES` to a JSON array of process IDs to restrict that
traversal. Without an artifact the test reports that it skipped. CI runs it
against the artifacts that the export integration tests generate: `d d~ > z g`
in the topology-replay and all-flow-union layouts and with packed payloads, a
grouped `q q~ > t t~ g` set with an explicit alias, flavor-blind process-group
members (including crossed initial states), and massive top sources, the
`u u~ > j j` flavor-union artifact, and a crossing-on `p p > j j` union
artifact. For every flavor-union member it also compares the member's
interpreted program bit for bit with its template's `evaluate_assignments`,
the path that evaluates crossed members, which cannot be loaded.

```sh
RUSTICOL_RECURRENCE_ARTIFACT=/path/to/artifact \
  cargo test -p rusticol-core --lib recurrence_export_generated_artifact_matches_every_helicity_bit -- --test-threads=1
```

The ordinary focused export tests exercise zero-factor certified copies,
in-place scaling, spin-2 sources, direct and scaled kernels with both write
modes, nonunit replay multiplicities, group factors, and imaginary/general
fanout scatter factors without requiring an external artifact. Their expected
values come from Rusticol's own source, certified-reuse, identity-finalization,
closure and fanout-scale executors, its kernel output adapter, and its replay,
reduction and group-factor arithmetic.
