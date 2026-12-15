# Loop-induced processes in MG7 through UMAMI (phase 1)

Dec 15, 2026

## Goal

`generate g g > h h [noborn=QCD]`, `output mg7`, `launch` gives a cross section and unweighted events, with the full loop matrix element in the integrand. The matrix element comes from one of two providers behind the same UMAMI interface:

- **MadLoop**, unchanged, running in worker processes
- **pyAmpliCol**, in process, with one runtime per UMAMI instance

The phase-space channels always come from MadGraph's loop diagrams, whichever provider is used.

Not in this phase: the surrogate and its training (phase 2), GPU matrix elements, MLM merging, crossing, and the NLO integrand. The worker layer is shared with NLO and tested on one NLO virtual, see section 10.

Statements marked **(check)** are assumptions from reading the code that the named milestone has to confirm.

## Starting point

| Piece | Today |
| --- | --- |
| `output mg7` | Refuses a `LoopAmplitude`: `LOOP_INDUCED_FORMATS` (`export_v4.py:20001`), checked twice in `madgraph_interface.py` (about 14428 and 14446) and again in `export_cpp.py:3715` |
| Channel metadata | `export_mg7.py` reads `amplitude['diagrams']`, which for a loop amplitude mixes loop and counterterm diagrams |
| Contracted diagrams | `get_contracted_loop_diagram` exists, and `find_symmetry` already uses it |
| madspace | Takes vertices with any number of legs (checked up to 5). Has both channel-weight strategies: `denominators` needs nothing from the provider, `diagrams` needs `UMAMI_OUT_DIAGRAM_AMP2` |
| MadLoop | No C or UMAMI interface. Not thread-safe. Computes channel weights (AMP2) and colour-flow weights (JAMP2) in its madevent loop-induced output |
| pyAmpliCol | Evaluates loop-induced processes, but writes no `umami_*` library for them (`artifact_writer.py:1015`, `:1388`). Has no colour flows and no diagrams |

## Design

### 1. Providers and metadata are separate

`subprocesses.json` keeps its format. A loop-induced entry has the same channels, flavours, helicities and colour flows as a madmatrix entry, plus:

- `backend`: `"madloop"` or `"pyamplicol_loop"`
- `me_path`: the UMAMI library of the provider

The driver handles both with `MadgraphSubprocess`, not `AmplicolSubprocess`, because the channels are diagram-based. Only two places depend on the provider: how the library is built (`compile_matrix_elements`) and which inputs and outputs are requested.

The driver learns what a library can do from `umami_supported_inputs` and `umami_supported_outputs`, not from the backend name.

### 2. What a provider must supply

| Key | MadLoop | pyAmpliCol | Use |
| --- | --- | --- | --- |
| `IN_MOMENTA`, `IN_ALPHA_S` | required | required | |
| `IN_FLAVOR_INDEX` | yes | yes | only index 0 at first |
| `IN_RANDOM_HELICITY`, `OUT_HELICITY_INDEX` | yes | to add | event record, optional helicity sampling |
| `IN_RANDOM_COLOR`, `OUT_COLOR_INDEX` | yes | no | event record |
| `OUT_MATRIX_ELEMENT` | required | required | averaged over initial states, with identical-particle factors, as for madmatrix |
| `OUT_DIAGRAM_AMP2`, `OUT_DIAGRAM_INDEX` | yes | no | `diagrams` strategy |
| `OUT_LOOP_STATUS` | yes | yes | new provisional key, see section 7 |

A loop-induced matrix element is finite, so there is no explicit dependence on the renormalization scale and α_s is enough. A provider that needs μ_R as an input sets it to a fixed value, and a test checks that the result does not depend on it.

### 3. Exporter

A loop-aware subclass of `OneProcessExporterMG7` overrides the steps that assume tree diagrams:

- **Diagrams:** the loop diagrams with `type > 0`, each replaced by its contracted diagram. Counterterm diagrams are dropped.
- **Channels:** `find_symmetry` and the existing topology code run on that list.
- **`diagram_count`:** the number of loop diagrams, matching the size of MadLoop's AMP2 array.
- **Colour:** flows from the loop colour basis, see section 5.
- **`qcd_power`:** from the orders of the loop diagrams.
- **Flavours:** one flavour per subprocess. MG5 has the same restriction for loop-induced processes.
- **Crossing:** off.

The refusals are lifted only for `mg7`. Processes outside the scope above (for example, a mix of tree-level and loop-induced subprocesses in one output) still get a clear error.

The provider is chosen at output time, proposed as `output mg7 DIR --loop_provider=madloop|pyamplicol`.

### 4. Channel weights

Both strategies are supported:

- **`diagrams`** when the provider returns `OUT_DIAGRAM_AMP2`. MadLoop's AMP2 for a configuration is the squared sum of all loop amplitudes with that contracted topology, stored at the slot of the configuration's first diagram (`config_index_map`). The existing `amp2_remaps` (diagram to channel) can then be used as it is.
- **`denominators`** for every provider.

Requesting `diagrams` from a provider without AMP2 is an error at startup. The default is decided by the comparison in M3.

Two points need care:

- **Numbering.** MadLoop's configurations come from `IdentifyConfigTag`, MG7's channels from `IdentifySGTopologyTag`. Both must be built from the same list of contracted diagrams. The exporter checks that every filled AMP2 slot maps to exactly one channel and that every channel has a slot.
- **Cancellations.** AMP2 contains no interference between configurations, and all weights can vanish. MG5 falls back to flat weights when their sum is below 1e-5 of the matrix element. The adapter does the same, so that madspace never normalizes a zero sum.

### 5. Colour

MadLoop projects the amplitudes on a trace basis and sums over colour exactly. Its JAMP2 gives one positive weight per basis element. The exporter writes the basis elements as `color_flows`, and the adapter picks one with `IN_RANDOM_COLOR`, restricted to the flows allowed for the chosen diagram as at tree level. The translation of trace-basis elements, including products of traces, to LHE colour lines follows the madevent output **(check, M2)**.

pyAmpliCol has no colour flows for loop-induced processes. In this phase it is accepted only when the process has a single colour flow, such as g g > h h or g g > z z. Other processes are refused at output, with a message pointing to MadLoop. Lifting this needs colour-flow weights from pyAmpliCol.

### 6. Helicities

Two modes, both with the helicity index returned for the event record:

- **Sum:** evaluate all good helicities and pick the index in proportion to their contributions.
- **Sample:** evaluate one helicity per point.

The amplitude is squared after the loop integration, so every helicity needs its own reduction. Tensor integrals can be reused between the helicities of a point, which makes the sum cheaper than its number of terms suggests. M3 measures which mode gives more events per CPU time. The first version uses the sum, because it is simpler and has the smaller variance.

### 7. Unstable points

`UmamiStatus` describes a whole call, so one bad point would abort the run. Instead, the library returns a status per event in `OUT_LOOP_STATUS`, the key already proposed in [NLO matrix elements through UMAMI](NLO_matrix_elements_through_UMAMI.md), with one common meaning for both providers:

| Status | Meaning | Treatment |
| --- | --- | --- |
| 0 | stable | used |
| 1 | rescued at higher precision | used, counted |
| 2 | accuracy not established | used, counted |
| 3 | failed, or not finite | weight 0, counted |

Rescue at higher precision is done inside the provider. The run prints the fractions and warns when the fraction with status 3 exceeds 1e-3. It does not stop. Setting failed points to zero biases the cross section by roughly their share, so the count must be visible in the results.

### 8. MadLoop in worker processes

```
madspace thread -> libmadloop_umami.so -> shared memory -> worker process (MadLoop)
```

- **Worker:** one executable per subprocess directory, linked there against the normal MadLoop build. It loops over: wait for a batch, evaluate it, write the results, signal.
- **Client library:** one per subprocess directory, next to the worker. It exports `umami_*` and contains no Fortran. `umami_matrix_element` copies the inputs to shared memory, wakes a worker and waits.
- **Protocol:** a versioned header (command, batch size, requested outputs) followed by flat arrays. Nothing in it is specific to loop-induced processes.
- **Number of workers:** each client library keeps a list of its idle workers. A call takes one, or starts one if none is idle. No more workers than madspace threads can compute at the same time, because each calling thread waits for its worker. Idle workers cost memory but no CPU, and exit after a timeout. Workers of one subprocess share their code pages, so the cost is the private memory per worker, measured in M2.
- **Start:** `posix_spawn`, not `fork`, since the driver already has threads. Workers find `MadLoop5_resources` through an explicit path.
- **Initialization:** the helicity and loop filters are computed once when the library is built. Workers only read them.
- **Parameters:** the param card is read at start, and α_s is updated per event.
- **End:** `umami_free` closes the connection. Workers also exit when their pipe to the parent closes, so a killed run leaves nothing behind.
- **Crashes:** the client restarts the worker and retries the batch point by point. A point that crashes again gets status 3. After a fixed number of restarts the run stops with the worker's log.

**Why not one pool for all subprocesses.** It would need an executable that links all of them, built outside the subprocess directories. This works for loop-induced outputs, where routines carry a prefix per subprocess (`ML5_<id>_<group>_<element>_`) and each has its own `UNIQUE_ID`. It does not work for NLO:

- MadFKS deliberately writes MadLoop without a prefix (`export_fks.py:500`), so every `P*` directory defines the same `sloopmatrix` and COMMON blocks.
- Every NLO virtual has `UNIQUE_ID=1`, which numbers the COLLIER caches.
- Each `P*` directory has its own `MadLoop5_resources`.

One executable per directory keeps the build, the resources and the symbols of a subprocess where they are today, for both kinds of output.

This replaces the lock in the MadLoop section of the NLO plan. That section should be updated once this design is agreed.

### 9. pyAmpliCol in process

pyAmpliCol gets its own UMAMI library for loop-induced artifacts, separate from its tree library, whose headers assume positive flow weights:

- Each `umami_initialize` creates its own runtime with one internal thread, since madspace already runs one instance per thread.
- `OUT_MATRIX_ELEMENT` is the finite part of the squared loop amplitude, summed over the selected orders, with the same averaging factors as madmatrix.
- The provider's own per-event status is mapped to the table in section 7.
- It is built on the existing `rusticol_virtual_*` interface, which already takes batches in the UMAMI layout.
- Model parameters come from the run's param card. If an artifact fixes some parameters at generation, changing them must give an error, not a silently wrong result **(check, M4)**.

### 10. Overlap with NLO

The branch `madspace-fks` already has an NLO integrand that takes its matrix elements through UMAMI. Its Fortran provider (`madgraph/mg7/nlo/provider.py`, `fks_provider.f`) is also a separate process, one per `P*` directory. It serves Born, real, colour-linked Borns, virtual and more over two pipes. There is one process per subprocess, called through Python behind a lock, so it does not scale with threads.

| Part | Shared with NLO? |
| --- | --- |
| Worker start, shared memory, worker list, crash handling, client library | yes, identical |
| MadLoop initialization, filters, resources, stability status | yes, nearly identical |
| MadLoop call | same routines, different outputs: \|A_loop\|², AMP2, JAMP2 here, finite part and poles per order there (`OUT_LOOP`), with μ_R as an input |
| Channels, colour flows, exporter, driver | no, loop-induced only |
| Born, real, colour and spin correlations | no, not MadLoop |

The split:

- **In this phase:** build the shared layer with a list of commands instead of one fixed call, and test it on one NLO virtual at the level of single points (p p > t t~ [virt=QCD] against MadLoop standalone). This keeps the protocol honest at little extra cost.
- **On `madspace-fks`, afterwards:** put `fks_provider.f` behind the shared layer. All its blocks then run on several workers without Python and without the lock.
- **Not here:** Born and real from MadMatrix or pyAmpliCol. They are separate work with separate open questions in the NLO plan.

Both branches append keys to `umami.h`. `OUT_LOOP_STATUS` is therefore provisional here: its position and meaning are settled with `madspace-fks`, which already appends `OUT_LOOP` and others, before this branch is merged. The NLO plan reserves the status key for MadLoop's raw `ret_code`, while section 7 uses a meaning common to all providers.

## Milestones

**M1: channels without a matrix element.** Loop-aware exporter, refusals lifted, `dummy_matrix_element`.
- The channels of g g > h h, g g > z z and g g > h g match the topologies in madevent's `configs.inc`.
- With the dummy matrix element, the phase-space volume agrees with a flat generator for all three.

Status: done (`madgraph/iolibs/export_mg7_loop.py`), checked for g g > h h, g g > z z, g g > h g, p p > h j and g g > h h h.

- A channel has one entry per configuration (the propagators outside the loop), at the index of its first loop diagram, counterterms not counted. This is madevent's `CONFSUB` minus 1, so `UMAMI_OUT_DIAGRAM_AMP2` needs the configuration's weight in that slot.
- All loops are taken as channels; madevent drops those with more than `max_npoint_for_channel` legs (3 by default), so g g > h h h has a pentagon channel here only.
- `[LIxtree=...]` is refused: its tree diagrams would have no channels.
- Until M2, a launch without `dummy_matrix_element` stops with an error.

**M2: MadLoop adapter.** Worker, client library, build step.
- Single points agree with MadLoop standalone to near machine precision.
- 1 and N workers give identical results.
- Killing a worker, or the parent, behaves as described in section 8.
- The virtual of p p > t t~ through the same layer agrees with MadLoop standalone, finite part and poles.
- The private memory per worker is measured.

**M3: full runs with MadLoop.**
- Cross sections agree with MG5 madevent within errors for g g > h h, g g > z z, g g > h g and g g > z z > 4l.
- Distributions, helicities and colour flows agree as well, and Pythia accepts the events.
- `diagrams` and `denominators`, and helicity sum and sampling, are compared by weighted-sample throughput. The defaults follow from this.
- The scaling with the number of workers is measured.

**M4: pyAmpliCol library.**
- Single points agree with MadLoop, including after a change of the param card.
- The cross sections of g g > h h and g g > z z agree with M3.

**M5: production features.** Gridpacks, multi-particle processes such as `p p > h j [noborn=QCD]` with quark channels, documentation and CI tests.

M4 depends only on M1, so it can run in parallel with M2 and M3.

## Risks

- **Cost per point.** MadNIS and the survey call the full matrix element often. This phase may be slow for anything beyond 2 → 2. The surrogate is the intended answer, so phase 1 is judged on correctness and scaling, not on speed.
- **AMP2 numbering.** A mismatch biases nothing visibly but makes sampling inefficient, hence the check in the exporter.
- **Colour flows with several traces** are the least tested part. g g > h g has two flows but only single traces. Products of traces need four coloured legs, so g g > h g g at single points is the first real test.
- **Conventions between providers** (averaging factors, order selection, widths, complex masses) can differ. The single-point comparisons in M2 and M4 come before any integration.

## Decisions

- MadLoop comes first, pyAmpliCol second.
- The provider is chosen at output time.
- pyAmpliCol is limited to processes with a single colour flow for now.
- Failed points get weight 0, with a warning.
- The worker layer is shared with NLO and tested here on one NLO virtual. The NLO provider moves onto it later, on `madspace-fks`.

## Before merging

- Agree on the position and meaning of `OUT_LOOP_STATUS` with the NLO work. Until then, the key can change without notice.
