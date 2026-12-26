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

MadLoop projects the amplitudes on a trace basis and sums over colour exactly. Its JAMP2 gives one positive weight per basis element. The exporter writes the basis elements as `color_flows`, and the adapter picks one with `IN_RANDOM_COLOR`, restricted to the flows allowed for the chosen diagram as at tree level. The translation of trace-basis elements, including products of traces, to LHE colour lines follows the madevent output **(check, M3)**.

pyAmpliCol has no colour flows for loop-induced processes. In this phase it is accepted only when the process has a single colour flow, such as g g > h h or g g > z z. Other processes are refused at output, with a message pointing to MadLoop. Lifting this needs colour-flow weights from pyAmpliCol.

### 6. Helicities

Two modes, both with the helicity index returned for the event record:

- **Sum:** evaluate all good helicities and pick the index in proportion to their contributions.
- **Sample:** evaluate one helicity per point.

The amplitude is squared after the loop integration, so every helicity needs its own reduction. Tensor integrals can be reused between the helicities of a point, which makes the sum cheaper than its number of terms suggests. M3 measures which mode gives more events per CPU time. The first version uses the sum, because it is simpler and has the smaller variance.

### 7. Unstable points

`UmamiStatus` describes a whole call, so one bad point would abort the run. Instead, every event gets a status. For now the MadLoop library only counts them (`loop_statistics`), and the driver prints the counts at the end of the run; `umami.h` is unchanged. The per-event output is `OUT_LOOP_STATUS`, the key already proposed in [NLO matrix elements through UMAMI](NLO_matrix_elements_through_UMAMI.md), with one common meaning for both providers:

| Status | Meaning | Treatment |
| --- | --- | --- |
| 0 | stable | used |
| 1 | rescued at higher precision | used, counted |
| 2 | accuracy not established | used, counted |
| 3 | failed, or not finite | weight 0, counted |

MadLoop gives a return code per helicity. A helicity that is unstable at every precision fails the point only if its estimated error exceeds 1% of the sum, otherwise the point has status 2. Vanishing helicities are often "unstable" and would fail good points.

MadLoop's own rescue is not safe. In g g > z z at small transverse momentum, Ninja and CutTools are wrong by many orders of magnitude, also in quadruple precision, and still pass the accuracy test with estimates like 1e-8. COLLIER is smooth there. The order `7|6|1` (the default for loop-induced processes in standalone, and in madevent when it sums over helicities) hands points to Ninja when COLLIER's estimate is poor; madevent starts with Ninja (`6|7|1`) when it samples helicities. In a run without COLLIER, such points gave one g g > z z channel 1350(950) pb, while the whole p p > z z cross section is 1.6 pb. The output therefore uses COLLIER alone (`MLReductionLib = 7`), and warns if it is not installed. Why both other libraries fail together is not understood; the scalar integrals they share are a candidate.

Rescue at higher precision is done inside the provider. The run prints the fractions and warns when the fraction with status 3 exceeds 1e-3. It does not stop. Setting failed points to zero biases the cross section by roughly their share, so the count must be visible in the results.

### 8. MadLoop in worker processes

```
madspace thread -> libmadloop_umami.so -> shared memory -> worker process (MadLoop)
```

- **Worker:** one executable per subprocess directory, linked there against the normal MadLoop build. It loops over: wait for a batch, evaluate it, write the results, signal.
- **Place:** a standalone MadLoop output nested in the process directory, `MadLoop/{Cards,Source,lib,SubProcesses/P*}`, with the code of the channel weights that madevent has. The worker and the client library are built there at the launch.
- **Client library:** one per subprocess directory, next to the worker. It exports `umami_*` and contains no Fortran. `umami_matrix_element` copies the inputs to shared memory, wakes a worker and waits.
- **Protocol:** a versioned header (command, range of rows, progress) followed by one row of inputs and one of outputs per event. The rows of a loop-induced process and of a virtual are in `loop_worker.h`.
- **Number of workers:** one per UMAMI instance, so one per madspace thread and subprocess, started at the first call. Idle workers cost memory but no CPU, and exit after 5 minutes; the next call starts a new one. Workers of one subprocess share their code pages, the private memory is about 5 MB for g g > z z.
- **Start:** `posix_spawn`, not `fork`, since the driver already has threads. Workers find `MadLoop5_resources` through an explicit path.
- **Initialization:** MadLoop's own filters are off. The library finds the vanishing and the equal helicities once per param card, at 5 fixed points, and gives the result to all its workers. Every worker then starts with the same warm-up calls: COLLIER's cache and the helicity filter of the Born are learned on the first calls and change the last digits.
- **Parameters:** the param card is read at start, and α_s is updated per event.
- **End:** `umami_free` closes the connection. Workers also exit when their pipe to the parent closes, so a killed run leaves nothing behind.
- **Crashes:** the client restarts the worker and goes on at the point that crashed. If it crashes again it gets status 3. After 20 restarts the run stops with the worker's log.

**Why not one pool for all subprocesses.** It would need an executable that links all of them, built outside the subprocess directories. This works for loop-induced outputs, where routines carry a prefix per subprocess (`ML5_<id>_<group>_<element>_`) and each has its own `UNIQUE_ID`. It does not work for NLO:

- MadFKS deliberately writes MadLoop without a prefix (`export_fks.py:500`), so every `P*` directory defines the same `sloopmatrix` and COMMON blocks.
- Every NLO virtual has `UNIQUE_ID=1`, which numbers the COLLIER caches.
- Each `P*` directory has its own `MadLoop5_resources`.

One executable per directory keeps the build, the resources and the symbols of a subprocess where they are today, for both kinds of output.

This replaces the lock in the MadLoop section of the [NLO plan](NLO_matrix_elements_through_UMAMI.md), which describes the workers since December 18.

### 9. pyAmpliCol in process

pyAmpliCol gets its own UMAMI library for loop-induced artifacts, separate from its tree library, whose headers assume positive flow weights:

- Each `umami_initialize` creates its own runtime with one internal thread, since madspace already runs one instance per thread.
- `OUT_MATRIX_ELEMENT` is the finite part of the squared loop amplitude, summed over the selected orders, with the same averaging factors as madmatrix.
- The provider's own per-event status is mapped to the table in section 7.
- It is built on the existing `rusticol_virtual_*` interface, which already takes batches in the UMAMI layout.
- Model parameters come from the run's param card. If an artifact fixes some parameters at generation, changing them must give an error, not a silently wrong result (see M4).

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
- **On `madspace-fks`, afterwards:** put `fks_provider.f` behind the shared layer. All its blocks then run on several workers without Python and without the lock. Done on 26 December: the process handling is in `worker_process.h` and `worker_process.hpp`, for both kinds of worker, see the [NLO plan](NLO_matrix_elements_through_UMAMI.md#the-fortran-provider-in-worker-processes).
- **Not here:** Born and real from MadMatrix or pyAmpliCol. They are separate work with separate open questions in the NLO plan.

Both branches append keys to `umami.h`. `OUT_LOOP_STATUS` is therefore provisional here. On `madspace-fks` it follows `OUT_LOOP` and the other NLO keys, with the meaning of section 7 common to all providers, and `OUT_LOOP_ACCURACY` after it.

## Milestones

**M1: channels without a matrix element.** Loop-aware exporter, refusals lifted, `dummy_matrix_element`.
- The channels of g g > h h, g g > z z and g g > h g match the topologies in madevent's `configs.inc`.
- With the dummy matrix element, the phase-space volume agrees with a flat generator for all three.

Status: done (`madgraph/iolibs/export_mg7_loop.py`), checked for g g > h h, g g > z z, g g > h g, p p > h j and g g > h h h.

- A channel has one entry per configuration (the propagators outside the loop), at the index of its first loop diagram, counterterms not counted. This is madevent's `CONFSUB` minus 1, so `UMAMI_OUT_DIAGRAM_AMP2` needs the configuration's weight in that slot.
- All loops are taken as channels; madevent drops those with more than `max_npoint_for_channel` legs (3 by default), so g g > h h h has a pentagon channel here only.
- `[LIxtree=...]` is refused: its tree diagrams would have no channels.
- The exporter refused some processes with quark lines (p p > z j, p p > z z), because diagrams of one configuration got different symmetry tags. Fixed in M2.

**M2: MadLoop adapter.** Worker, client library, build step.
- Single points agree with MadLoop standalone to near machine precision.
- 1 and N workers give identical results.
- Killing a worker, or the parent, behaves as described in section 8.
- The virtual of p p > t t~ through the same layer agrees with MadLoop standalone, finite part and poles.
- The private memory per worker is measured.

Status: done (`madgraph/iolibs/template_files/loop_worker/`, `export_mg7_loop.py`, `compile_loop_induced` in `madgraph_process.py`), measured on an Apple laptop with COLLIER.

- 40 points each of g g > h h, g g > h g and g g > z z, from near threshold to 6 TeV, agree with MadLoop standalone to 3e-12. g g > t t~ and u u~ > t t~ virtuals agree to 1e-13 for the finite part and both poles.
- The results of 1 and 4 workers are identical to the last bit, also when workers are killed on the way. 4 workers are 3.3 to 3.7 times faster than 1.
- A worker exits when its parent is killed. A point that crashes the worker gets weight 0 and changes no other point.
- The footprint is 4 to 5 MB per worker.
- A point costs 0.8 ms for g g > h h, 1.4 ms for g g > h g and 5.3 ms for g g > z z.
- Cross sections of the two channel-weight strategies agree: g g > h h, g g > h g (also with flat phase space), p p > h j. No comparison with madevent yet (M3).
- Refused for now: gridpacks (added in M5), GPU devices, and a matrix element that merges several flavours in MadLoop.
- A virtual with several flavours per matrix element would need the flavour index in the input row.

**M3: full runs with MadLoop.**
- Cross sections agree with MG5 madevent within errors for g g > h h, g g > z z, g g > h g and g g > z z > 4l.
- Distributions, helicities and colour flows agree as well, and Pythia accepts the events.
- `diagrams` and `denominators`, and helicity sum and sampling, are compared by weighted-sample throughput. The defaults follow from this.
- The scaling with the number of workers is measured.

Status: done. All runs at 13 TeV with NNPDF40_lo_as_01180 and fixed scales of 91.188 GeV; madevent with `MLReductionLib = 7|6|1`.

| Process | mg7 | madevent |
| --- | --- | --- |
| g g > h h | 18.99(7) fb | 19.04 fb (error below 0.1%) |
| g g > h g | 8.437(25) pb | 8.457(27) pb |
| g g > z z, pT(Z) > 10 GeV | 1.077(2) pb, two runs | 1.077(1) pb |
| g g > e+ e- mu+ mu- / a h | 1.618(3) fb, four runs | 1.606(4) fb |

- The four-lepton cross sections differ by 0.7%, which is 2.4 standard deviations. Cuts, scales, PDFs and parameters are the same. The excess seems to sit in off-shell Z pairs and at large four-lepton masses. Accepted as good enough, since madevent often undersamples a little; not investigated further.
- With 10000 events each (2000 for the four leptons), the distributions of pT, rapidity and mass, the helicity configurations and the colour flows agree.
- Helicities of massive particles need the same frame. mg7 evaluates in the lab frame unless `me_frame` is set, at tree level as well, while madevent uses the partonic rest frame. The Z helicities of g g > z z agree with `me_frame = [1, 2]` and differ strongly without it. Loop-induced outputs therefore have `me_frame = [1, 2]` as their default since December 2026; other unpolarised outputs keep the lab frame.
- madevent cannot run with COLLIER alone: it counts vanishing helicities as unstable and stops.
- Pythia 8 showers 2000 of 2000 events of each of the four samples.
- g g > h g g: the JAMP2 permute with the gluons as the colour lines in `color_flows` do, and in the collinear limits only the flows in which the two gluons are colour connected survive. There is no comparison of full runs with madevent: at 44 ms per point it takes too long.
- Configurations with a contact vertex inside the t-channel are left out (2 of 14 in g g > h g g), since madspace has no mapping for them. The other channels cover their phase space: multichannel and flat integration of the dummy matrix element agree.

Number of points needed for a given error, as (relative error)^2 x points in units of 1:

| Process | `diagrams` | `denominators` |
| --- | --- | --- |
| g g > h h | 1.07 | 0.98 |
| g g > h g, four seeds | 2.6-3.0 | 1.4-1.5 |
| g g > z z | 1.1-1.2 | 0.59 |
| g g > e+ e- mu+ mu- | 1.8-2.2 | 1.7 |

The cost per point is the same, so `denominators` is the default for loop-induced outputs.

Sampling one helicity is estimated from the time of one helicity alone and the spread of the helicity fractions, as the gain in weighted-sample throughput over the sum:

| Process | Time sum / one | Gain at RSD 0.5 | at 1.0 | at 1.5 |
| --- | --- | --- | --- | --- |
| g g > h h | 1.1 | 0.85 | 0.99 | 1.03 |
| g g > h g | 1.7 | 0.46 | 0.82 | 0.96 |
| g g > z z | 4.1 | 0.50 | 1.06 | 1.33 |
| g g > e+ e- mu+ mu- | 4.4 | 0.58 | 1.21 | 1.51 |

With the RSD of these runs (0.5 to 0.9, and 1.5 for the four leptons) sampling only pays for the four leptons, so the sum stays the only mode. (Superseded: these estimates are for helicities in the lab frame, see "Helicity sampling" below.)

Points per second against the number of workers, on 4 performance and 4 efficiency cores:

| Process | 1 | 2 | 4 | 8 |
| --- | --- | --- | --- | --- |
| g g > h h | 1254 | 2464 | 4658 | 5785 |
| g g > h g | 722 | 1311 | 2347 | 3465 |
| g g > z z | 167 | 352 | 614 | 756 |
| g g > e+ e- mu+ mu- | 138 | 267 | 481 | 518 |

**M4: pyAmpliCol library.**

- Single points agree with MadLoop, including after a change of the param card.
- The cross sections of g g > h h and g g > z z agree with M3.

Status: done (`madgraph/iolibs/template_files/loop_pyamplicol/`, `PyAmplicolExporterMG7` in `export_mg7_loop.py`, `generate_loop_induced` in `amplicol_generation.py`), measured on an Apple laptop. The linker options for Linux are untested.

How it works:

- The artifact is evaluated at alpha_s = 0.118, and each squared order is rescaled to the alpha_s of the point. mu_R^2 is set to s: the finite result does not depend on it.
- The other parameters are read from the param card. At output, an artifact parameter that is missing from the card is an error unless its value is 0 or 1 (MadGraph removes those). A card without a needed entry fails when the library starts. The models tried have no parameter fixed at generation that the card can change, so the error of the runtime for that case has not been triggered.
- The exporter compares the squared orders of the artifact with those of the MadGraph diagrams.
- Particles are passed with their names in the UFO model, which MadGraph renames (`mu-` is `m-`).
- Refused at output: several color flows, squared orders, decay chains, polarisations, required or forbidden s-channels, and several flavors in one matrix element.
- There are no squared diagrams, so `sde_strategy = diagrams` is refused at launch. The diagram of the event record is drawn from the propagator denominators.
- Non-finite points get weight 0 without affecting the rest of the batch.

Single points against MadLoop (random points, 270 GeV to 4 TeV, boosted, random alpha_s), largest relative difference of |M|^2:

| Process | Default card | Changed m_t, m_b, m_h, Gamma_Z |
| --- | --- | --- |
| g g > h h | 7e-6 | 2e-6 |
| g g > z z | 1e-8 | 5e-9 |
| g g > e+ e- mu+ mu- / a h | 6e-8 | 9e-8 |
| u u~ > h g | 2e-14 | not run |

The differences in g g > h h come from MadLoop: pyAmpliCol agrees with its own double-double evaluation to 1e-12 at such points. The helicity fractions agree within the resolution of the test (2e-4).

Cross sections, same setup as M3:

| Process | pyAmpliCol | MadLoop (M3) | madevent |
| --- | --- | --- | --- |
| g g > h h | 18.99(6) fb | 18.99(7) fb | 19.04 fb |
| g g > z z, pT(Z) > 10 GeV | 1.076(2), 1.082(2) pb | 1.077(2) pb | 1.077(1) pb |
| g g > e+ e- mu+ mu- / a h | 1.620(5) fb | 1.618(3) fb | 1.606(4) fb |

Distributions and helicities of the events agree with the reference samples.

Accuracy: every point is reported as stable unless the runtime says otherwise, because its stability checks are off (they cost about a factor 2.4). Against double-double on 1500 generated events, the 99% quantile of the error is 2e-9 for g g > z z and 1e-7 for four leptons, the largest error 5e-7 and 3e-5. At p_T down to 10 MeV the largest error is 5e-7. So the checks stay off, and "stable" is an assumption here, not a measurement.

Speed in points per second (MadLoop: one worker, with COLLIER):

| Process | MadLoop, 1 worker | 1 thread | 2 | 4 | 8 |
| --- | --- | --- | --- | --- | --- |
| g g > h h | 1366 | 4325 | 8399 | 15325 | 19737 |
| g g > z z | 181 | 634 | 1201 | 2072 | 2686 |
| four leptons | 141 | 833 | 1589 | 2824 | 3718 |

Each library is 70 MB, because the runtime is linked into it.

**M5: production features.** Gridpacks, multi-particle processes such as `p p > h j [noborn=QCD]` with quark channels, documentation and CI tests.

Status: done (`madgraph/mg7/loop_gridpack.py`, `docs/source/loop_induced.rst`), the CI steps and everything on Linux (`ldd`, `LD_LIBRARY_PATH`) not run yet.

- A gridpack has the provider directories at the same relative paths, with the files read at run time only. For MadLoop it also has the shared libraries of the worker (reduction libraries, gfortran) in `MadLoop/runtime_lib`, which the UMAMI library puts on the library path of the worker. `include_source` is refused.
- Gridpacks moved away from their process directory: g g > h g (MadLoop) gives 8.427(15) pb, M3 8.437(25) pb; g g > h h (pyAmpliCol) 19.00(3) fb, M3 18.99(7) fb. Sizes 42 MB and 102 MB, mostly madspace and the pyAmpliCol runtime.
- p p > h j with four flavors: 11.59(3) pb, madevent 11.55(2) pb, cluster mode (`local_parallel`, 2 jobs) 11.55(3) pb. Distributions, helicities and colour flows of 20000 events agree.
- pyAmpliCol refuses p p > h j because of g g > h g. Of the quark channels alone, only u u~ > h g was run (M4).
- The default gridpack optimisation takes about 1.5M points for g g > h g (9 minutes with 4 threads). `vegas.max_batch_size = 1000` needs 60k points. The cluster default `fix_max_weight = true` generates 100k events per channel. Both defaults are kept.
- CI: `test_madloop_worker_*` in `acceptancetest_mg7.yml`, the pyAmpliCol tests except the gridpack one in `pyamplicol.yml`, which has no madspace.

M4 depends only on M1, so it can run in parallel with M2 and M3.

## Helicity sampling

Added after M5: `phasespace.helicity_mode = "sample"`, default `"sum"`.

- The integrand draws the helicity with a `DiscreteSampler` (`discrete_helicity`) after the permutation and before the cuts, and passes it on as `UMAMI_IN_HELICITY_INDEX`. The probabilities start equal and adapt in the survey with the criterion of the other discrete variables (the mean contribution), also without `adaptive_discrete`.
- Cut events do not count for the probabilities. (For flavours with `adaptive_discrete` they count as flavour 0, not changed here.)
- A helicity whose weights all vanish gets probability zero once it has had 20 events after cuts, or 1000 with several flavours, as it may be non-zero for a rare flavour only.
- It works with MadLoop, pyAmpliCol and madmatrix. Fallback to the sum, with a warning: `[surrogate]`, MadtRex reweighting, interferences. `[amplicol]` always uses the sum.
- MadLoop: the worker evaluates the given helicity only. A point fails if the accuracy of that helicity is worse than 1% and it is unstable at every precision. This affects 1e-4 of the points of g g > z z, none with the sum.

10000 events, 4 threads, total wall time of a run in seconds (pyAmpliCol: mean of three seeds, MadLoop: one seed):

| Process | Provider | Sum | Sample |
| --- | --- | --- | --- |
| g g > z z | MadLoop | 430 | 214 |
| g g > z z | pyAmpliCol | 139 | 68 |
| four leptons, no a or h | MadLoop | 648 | 276 |
| four leptons, no a or h | pyAmpliCol | 117 | 63 |

Cross sections, distributions and helicities of sum and sample agree. For tree-level matrix elements of madmatrix sampling is slower, CPU time of the generation for 20000 events: p p > e+ e- j 2.0 s (sum) and 5.2 s, g g > t t~ g g 35 s and 48 s, leptonic W W Z 11 s and 21 s.

With MadNIS a `DiscreteFlow` learns p(h | latent, permutation) as a correction to the survey probabilities, which stay as a fixed prior, so that vanishing helicities stay at zero. A fraction `madnis.helicity_prior_floor` (5%) of the helicities is drawn from the prior alone against starvation, and `madnis.helicity_logit_bound` can bound the correction (off: it made no difference). The flavour network also gets the helicity (one-hot).

pyAmpliCol, 10000 events, 1000 training batches, 4 threads, one seed, wall time of the training and CPU time of the generation:

| Process | Helicities | Training | Generation | Unweighting efficiency after cuts |
| --- | --- | --- | --- | --- |
| g g > z z | sum | 379 s | 29 s | 67% |
| g g > z z | sample | 96 s | 17 s | 29% |
| four leptons | sum | 258 s | 47 s | 30% |
| four leptons | sample | 99 s | 40 s | 12% |

Tree level, unweighting efficiency after cuts with MadNIS: p p > e+ e- j 25% (sum), 5% (survey probabilities), 10-12% (learned); g g > t t~ g g 8% (sum), 0.7% (learned). The sum stays better there.

Colour flows: with the sum the flow is drawn from the leading-colour weights summed over the helicities, with sampling from those of the sampled helicity. The two differ where |M_h|^2 is not proportional to its leading-colour weights. For g g > t t~ g g the flow fractions change by up to 6%, as evaluated directly with the matrix element; the difference seen between the event samples agrees with that. Processes with one flow are not affected.

Open: other criteria than the mean, such as a high quantile of the weights, once the interplay with the MadNIS prior is clear.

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
