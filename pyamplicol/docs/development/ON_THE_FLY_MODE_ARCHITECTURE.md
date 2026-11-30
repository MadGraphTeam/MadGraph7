---
title: "On-the-fly mode architecture"
nav_order: 8
parent: "Development Documentation"
---
<!-- SPDX-License-Identifier: 0BSD -->

# On-the-fly Mode Architecture

## Scope

On-the-fly execution is a distinct artifact and native runtime lane. Python
produces a compact process source projection; Rust authenticates it against the
prepared template/executor catalogs, builds and encodes the binary
`OnTheFlyProcessSeedV1`, and decodes and validates that seed at load. The lane
never constructs a `DirectRecurrencePlan`.

For LC, the native runtime accepts one arbitrary requested Cartesian family of
helicity ordinals times flow ordinals, subject to checked native `usize` sizes
and available resources. That family may range from one selector pair to the
complete all-helicity times all-flow product. Selected-flow/helicity-sum and
all-flow/single-helicity are the two campaign workloads; they are not
capability limits. NLC/full use an authenticated recurrence-v3 colour metric,
evaluate only canonical structural-owner amplitudes, and expose one public
`color:contracted` component rather than a selectable colour-flow axis.

Cold preparation constructs transient selector-local traces and groups their
operations into one executable family. Only the last successfully evaluated
family is retained. The mode is integrated with generation, artifact loading
and inspection, selected/resolved/total evaluation, `Runtime.clear()`,
profiling, the CLI, explicit one-point warm-up progress, and the native SDKs.
It is native-f64-only. Contracted NLC/full correctness is covered through the
complete n<=4 acceptance catalog; their rapidly growing cold selector product
is not claimed to be practical at high multiplicity.

## Production contract

### Binary seed and execution manifest

The Python projection contains process-owned source facts and policy inputs,
but no recurrence DAG, color plan, public-flow table, or direct plan. Rust
cross-checks it with the validated recurrence-template catalog, prepared
direct-executor catalog, and prepared-kernel-pack identity before producing the
PACBIN seed member.

`OnTheFlyProcessSeedV1` stores exactly these classes of data:

- process, compiled-model, recurrence-template-catalog,
  prepared-kernel-pack, and direct-template-catalog digests;
- the normalization semantic digest and convention, with seed construction
  requiring the raw-amplitude normalization factor to be exact one;
- source anchors: source/public slots, initial-state flag, LC color role,
  statistics, optional pairing-contract digest, and all concrete source
  states;
- per-state public/source helicities, source/current template identities and
  semantic digests, momentum sign, exact crossing phase, spin/chirality,
  flavour and quantum flow, color-seed proof, wavefunction family,
  particle/antiparticle/self-conjugate orientation, and optional prepared mass
  slot;
- the public-to-construction external permutation;
- coupling-order policy, positive hierarchy weights, and optional explicit
  user hard caps; and
- species pairing classes with balanced fundamental/antifundamental endpoints,
  plus the seed's semantic digest.

The seed does not store enumerated public axes, selector census, reference
color word, reflection policy, executable rows, or the runtime normalization
factors. Those facts have different owners:

- `execution.selector_policy` stores complete LC coverage, the optional
  reference color word, whether trace reflections are folded, and the
  authenticated physical helicity/flow census;
- `execution.runtime_metadata.normalization` stores LC color, averaging,
  identical-particle, global-coupling, and coupling-policy runtime factors;
  the runtime metadata also carries parameters, external legs, masses, and the
  decoded seed identity; and
- the runtime container manifest owns the canonical PACBIN and seed-member
  paths.

The selector adapter derives axes from the decoded seed plus manifest policy.
The normal load/evaluate/profile path does not materialize dense public axis
records. Explicit `.physics` access may populate a separate metadata cache;
that does not change the seed or native load contract.

There is no fallback to ordinary recurrence construction. In particular, OTF
must not call the global color-plan/projection/recurrence builders,
`build_replay_targets`, `finish_program`, or any `DirectRecurrencePlan`
constructor or loader.

### Coupling policy and first cold warm-up

The seed stores policy inputs, not always the effective runtime limits:

- `Explicit` uses the seed's optional hard-cap vector directly and performs no
  minimal-policy topology sweep.
- `Minimal` performs a process-global cold topology sweep. The sweep erases
  public helicity labels while retaining source support, state/spin, flavour
  and quantum ancestry, exact LC color, and fermion-pairing lineage. Explicit
  hard caps constrain that sweep. The hierarchy-minimal viable total orders
  define the effective per-order envelope used by every subsequent query until
  the process preparation is cleared.

Grammar preparation and minimal-policy resolution happen on the first genuinely
cold family preparation, not at artifact load or seed generation. Their result
is process-wide and reused by subsequent families. `Runtime.clear()` removes
the prepared grammar, effective policy, timing, families, and family semantic
bindings, so the next cold evaluation recomputes this warm-up. Generation and
warm-up therefore remain separately reportable timings.

The cold sweep indexes parent currents by source-support size and visits only
size-complementary pairs. Final closure additionally requires a singleton
anchor. These filters preserve the original candidate order and exact colour,
flavour and fermion-pairing checks; they avoid scanning pairs that cannot
possibly form the requested current.

### Selector family, transient traces, and retained rows

The public selector adapter accepts arbitrary subsets of the helicity and flow
axes. It checks the requested Cartesian product in `usize`, collects the
selected indices/IDs and native-internal `DecodedLcQueryV1` requests during
cold preparation, and preserves public order. Requesting both complete axes is
supported by the contract, although it can be expensive.

For each nonzero query, production constructs an
`OnTheFlyStructuralTraceV1`. This is the transient cold IR: it carries
query-local current/color identities, source/contribution/finalization/closure
operations, momentum forms, exact factors, pairing owners, workspace layout,
and structural proof. Prepared-executor parent order is authenticated and bound
before lowering.

The family builder consumes those traces, unions repeated currents, groups
executor rows, and records amplitude destinations. Transient traces are then
dropped; retained row groups keep the semantic keys and member bindings needed
by the executor, while the retained-state census reports zero query-local
traces. Structural-zero requests retain their public placement but need no
executable destination.

Family replacement is transactional. A candidate remains pending until its
first successful evaluation; a failed candidate is discarded without evicting
the last successful family. Successful promotion clears the old family and
retains exactly one selection and family. An executable family has its row
handle, destination map, and matching semantic bindings; a structural-zero
family has none of those executable members. `Runtime.clear()` leaves all
family-state counts at zero.

Compactness means that the artifact/load boundary has no dense recurrence plan
and that retained executable state belongs only to the requested Cartesian
family. It does not promise memory independent of that family's size: an
all-helicity times all-flow request may itself be large.

Warmed momentum preparation traverses contiguous phase-space-point planes.
Source bounds are checked once when the immutable family workspace is prepared;
each point retains the original momentum-term summation order. Only active
lanes are refreshed, with no warmed reallocation.

### Completed-cache snapshots

`NativeRuntime::save(path)` streams the completed retained OTF structure to a
snapshot; `load_cache(path)` restores it against a matching loaded process.
The Python facade and C/C++/Fortran/Rust SDKs expose the same operations and
format. This is independent of explicit warm-up: an ordinary successful
evaluation also leaves saveable state.
Small usage examples are maintained in
[Runtime and Selectors](../user/runtime-and-selectors.md#saving-an-otf-warm-cache)
and [Native APIs](../user/native-apis.md#saving-and-restoring-an-otf-cache).

The snapshot retains process preparation, grouped current rows, exact factors,
momentum forms, semantic executor references, and the public-selection and
amplitude-reduction mappings. Restoring the resolved coupling policy avoids
repeating its process-global topology sweep. Prepared kernels are rebound
from the original process output, while numeric workspaces are created afresh
and the receiving runtime's parameters remain in effect. No machine addresses
or evaluated currents are serialized. Successful restoration replaces the
previous cache transactionally; rejection leaves it unchanged.

Snapshot compatibility is tied to the existing process/seed/prepared-kernel
identities and a snapshot format version. A saved family follows the same
warmed execution path as one constructed in memory. The last-family retention
policy is unchanged: this is neither a history of evicted selections nor a
checkpoint of a partially constructed family.

### Prepared executors, source binding, and checked resources

The prepared executor pool is model/catalog-owned. At artifact load, source
domains are derived once from the process seed and template catalog and bound
to that pool. `OnTheFlySourceDomainBinding` is process/lane-owned and
query-independent; it survives family replacement and `Runtime.clear()`.
Family-specific semantic executor mappings are resolved and committed
transactionally beside the grouped rows.

Ownership order ensures grouped rows and resolved handles disappear before the
process source binding, which in turn disappears before the model-level pool.
Missing, ambiguous, or digest-mismatched semantic mappings fail closed.

Claims about checked resources are intentionally narrow. Selector counts,
Cartesian products, row/workspace offsets, and point/destination products use
checked size arithmetic. Specific large growth points use fallible reservation,
including seed/source projections, selector metadata caches, selected-family
and trace vectors, retained-family slots, and point/amplitude scratch buffers.
This is not a blanket claim that every Rust allocation is fallible.

All expansion-prone development commands run under the 30 GiB process-tree
watchdog.

### Public surface and limitations

OTF participates in the normal Python generation/load/runtime APIs, compact
inspection, explicit one-point warm-up, selected/resolved/total evaluation,
lifecycle clearing, benchmark/profile reporting, CLI workflows, and native
Rust/C/C++/Fortran APIs. The profile path reports generation separately from
generation plus first warm-up, and it records the native retained-family
census.

The runtime rejects non-f64 precision before expensive selector/physics work.
LC exposes flow selection. Contracted NLC/full reject flow selectors, apply the
authenticated colour factor exactly once, and reuse the same structural
query-family executor. External UFO-SM evidence includes the complete bounded
n<=4 acceptance catalog; this remains a bounded claim, not universal UFO
correctness.

## Validation

Focused tests cover seed/manifest validation, selector order and checked
products, source and semantic binding, transient trace construction, grouped
family rows, structural zeros, transactional failure/promotion, parameter
updates, `Runtime.clear()`, aliases/permutations, identical-fermion signs,
multi-line pairing, LC diagonal reduction, compact inspection, CLI/profile
workflows, and the generated C API.

For LC the matching recurrence artifact is the reference. Contracted NLC/full
colour is covered for the bounded catalogue through final-state multiplicity 4:
full colour against independent MadGraph targets at precision 200, NLC against
recurrence targets at precision 200. No practicality at higher multiplicity is
claimed for NLC/full.
