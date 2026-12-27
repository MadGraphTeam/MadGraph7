# Making the NLO Born use SIMD better: measurements and options

What it takes to lower the share of the MadMatrix Born (`--me_exporter=mg7`) in an aMC@NLO run. Base: `3b366fb86f`. **Option 1, the direct lookup, is implemented for every Born** (see "The direct lookup, as implemented"). The rest is a study: "today" in its tables is the base, before the direct lookup. It builds on `nlo_madmatrix_born_phase3c.md` (the Born library) and `nlo_mcatnlo_born_batches.md` (batching in MC@NLO).

Numbers are measured unless marked as estimated. The prototype of the library options is not in the tree (see "Prototype and reproduction").

## Summary

- **In MC@NLO the Born library is the smaller part of the Born time**: about 30 % in tt̄j, 10–15 % in e⁺e⁻j. The rest is Fortran around it: finding an already computed Born again, copying and rescaling all its results, and the `sborn` wrappers. At fixed order the library can dominate (70 % in gg→tt̄j).
- **Pages are full as soon as batching is on, but it is off by default**: `vector_size` is 1 in the NLO run card, and a Born then uses one lane of a page.
- **The library can be 5.6–7.4 times faster** for gg→tt̄g and 2.1–2.2 times for qq̄→tt̄g (8 to 32 events per call), with results equal to today's to 1.5e-14.
- **Library plus a direct lookup** lower the Born of a gg→tt̄j MC@NLO job from 4.99 to 2.09 % (`simd_256`) and from 4.75 to 2.11 % (`simd_512`), with byte-identical events. Real/Born goes from 4.8 to 12.2 and from 4.4 to 10.2: the expected factor of ten is reached in this channel.
- **Direct lookup: done, for every provider.** The Born falls from 5.0 to 4.2 % of a gg→tt̄j job, from 8.0 to 5.5 % for gQ→tt̄j and from 7.0 to 5.2 % for gQ→e⁺e⁻j, with byte-identical events.
- **Channel weight: done, for both exporters.** It is computed once per FKS sector instead of three times (option 1a), which saves 0.9 % of a gg→tt̄j job, 2.2 % for gQ→tt̄j and 1.6 % for gQ→e⁺e⁻j, and about 2 % of a complete tt̄j run on Turin.
- **SIMD algebra: done.** The Born library is 1.4 times faster for gg→tt̄g (18.1 to 12.9 µs per event with `simd_256`), 1.2–1.3 times for gQ→tt̄Q and 1.1 times for gQ→Qe⁺e⁻. The Born falls by a sixth in gg→tt̄j jobs, with byte-identical events.
- **Recycling: merged, and it works together with the SIMD algebra.** gg→tt̄g takes 4.3 µs per event instead of 17.1 (`simd_256`) and 3.8 instead of 21.4 (`simd_512`). The Born falls from 3.9 to 2.3 % of a gg→tt̄j job, from 5.0 to 4.3 % for gQ→tt̄j and from 4.5 to 4.3 % for gQ→e⁺e⁻j (`simd_256`), with byte-identical events.
- **Next**: the parity mirror, and `avx512y` or `simd_512` for the Borns on Genoa and Turin.

## The direct lookup, as implemented

Each provider's `adapter.f` (`madmatrix_provider` in `born_support.py`) has:

- `mcb_lookup_<n>`: the cache entry of a point, and the couplings each squared order is scaled with. The powers of g and e are kept until g, e or the model configuration changes.
- `mcb_born_<n>` and `mcb_link_<n>`: read the Born, or one colour link, from that entry.
- `mcb_direct_born_<n>` and `mcb_direct_link_<n>`: the lookup, then write straight into the caller's commons. `sborn` and the colour links of `sborn_sf` call these. No request, no result structure, no copy in between.
- `mcb_provider_<n>`: any other request (charge links, helicities, extra counterterms, EW Sudakov, other native contexts). It uses the same three routines, so there is one implementation of the algebra.

Three more changes, in what surrounds it:

- The loader tries the four entries used last (`lib%recent`) before the hash table. The full key (momenta, flavour, model configuration, g and g') is still compared. This does the work of a handle, and no caller has to know when an entry becomes invalid.
- `mc_born_frame` (`boost_to_frame.f` of mg7 outputs) keeps the momenta in the `me_frame` of the last point, so repeated requests are not boosted again.
- `mc_capture_model_state` allocates the state once.

It replaces the reuse of the previous result (`born_answers`, `request%links_only`). Outputs with the Fortran exporter are unchanged. Borns evaluated at the physical g (heft, `running.py` models) take the same path, with g in the key; they are still not prefetched.

The `lookups=` counter in the log is higher than before (gg→tt̄j: 211,248 instead of 164,785 for the same job): repeated requests now reach the cache. The numbers of evaluated and prefetched Borns do not change.

**Born, % of the job.** Old and new side by side in one Slurm job (manneback mb-cas203, Xeon 4214), `vector_size` 16, two rounds with the cores swapped:

| MC@NLO job | before | after | of which Fortran around the library |
|---|---|---|---|
| gg→tt̄j `simd_256` | 5.13, 4.86 | 4.21, 4.10 | 2.7 → 1.7 |
| gg→tt̄j `simd_512` | 4.80, 4.79 | 3.83, 4.06 | 2.7 → 1.9 |
| gQ→tt̄j `simd_256` | 7.99, 7.94 | 5.63, 5.44 | 6.3 → 3.9 |
| gQ→e⁺e⁻j `simd_256` | 6.87, 7.20 | 5.12, 5.21 | 5.3 → 3.4 |

This is less than the prototype gave (3.69 % for gg→tt̄j `simd_256`), which also evaluated the channel weight once per sector. What was left was mostly the number of requests, see the next section.

**Complete tt̄j run** (MadFlame `nlo_ttj`: 7 FKS P directories, 45 channels, 30,000 events, `simd_512`), nic6 Turin node (EPYC 9655), old and new at the same time on 16 cores each, `perf` at 49 Hz. MadFlame sets `ttj_turin_before2` and `ttj_turin_direct`:

| CPU s | before | direct lookup | ratio |
|---|---|---|---|
| Born, Fortran around the library | 112.9 | 61.7 | 0.55 |
| Born, library | 37.8 | 40.6 | 1.07 |
| Born, % of the run | 7.3 | 4.9 | |
| everything else (same code) | 1909 | 1974 | 1.034 |

The code that did not change took 3.4 % more CPU time on the cores of the new run, so the totals (2060 and 2076 s) do not show the gain. Corrected for that factor the Born takes 34 % less, 2.5 % of the run. In an earlier pair of runs the prototype (library changes and one channel weight per sector, no direct lookup) went from 7.3 to 5.5 %.

**These Turin runs had two jobs per core.** Each version was pinned to 16 cores but ran up to 32 jobs at once, and its set records `threads=32`. MadFlame takes the number of jobs from `nproc`, which follows `OMP_NUM_THREADS` when it is set, even beyond the pinned cores; Slurm sets it to the cores of the whole job, here 32. This holds for all six `ttj_turin_*` sets (jobs 226941, 227845, 228178).

- The wall times of these sets are not those of 16 jobs on 16 cores. This note quotes none.
- Both versions of a pair ran the same way, so the CPU shares can be compared. The absolute CPU seconds may be too high, because two jobs shared the caches of a core. That sharing may also be part of the differences between the two halves of the node (3.4 % here, 11–12 % in the next pair).
- For new runs: `export OMP_NUM_THREADS=<cores of the version>` before `MadFlame.sh`.

**Checks**, old against new:

- Bit-identical, `simd_128` (arm64): Born, squared orders, counterterm amplitudes, diagram weights, flows, colour and charge links, helicity sum and extra counterterms, at 6 points × 4 couplings per FKS sector, and the full `test_ME` log. 22 P directories: tt̄j (7), e⁺e⁻j (12), d d̄→h g in heft (physical g), u ū→d d̄ with QCD and QED, g u→tt̄u with extra counterterms.
- Grid jobs from the same grids: integrals identical in all digits, 200 events byte-identical, for gg→tt̄j (`vector_size` 1 and 16, `simd_256`; 16, `simd_512`), gQ→tt̄j and gQ→e⁺e⁻j (1 and 16, `simd_256`). Fixed order: gg→tt̄j `simd_256`, same integral.
- The same for a Born at the physical g, d d̄→h g in heft (`simd_128`, `vector_size` 1 and 16): integrals and 200 events identical, and the grid set-up over 3.4 million points.
- Complete tt̄j run through the interface (above): all printed cross sections, before and after event generation, are the same as without the change. The merged event files were not compared.
- Not run: GPU, an EW Sudakov run, a run with a boosted `me_frame` (only the unit test of the kept momenta).

## The channel weight, once per sector

`prepare_native_NLOPS_weights` (`fks_singular.f`) multiplies the MC counterterms, the FKS counterterms and the real emission of a sector by the weight of the integration channel. `include_multichannel_enhance` computed it for each of them: four Born requests and four changes of α_s per sector, nearly always for the same Born momenta. Now:

- `channel_weight(p)`: the weight at the Born momenta p and the current α_s.
- `native_channel_weights`: called once per sector, before α_s is set for the event. It returns the weight of the counterterms and that of the real emission. The second one needs its own Born only when its momenta differ (the global projection of final-state recoil maps with resonances, or no Born for the counterterms without event projection).
- `include_multichannel_enhance(imode,weight)` only multiplies the prefactors.

**The stored Born.** Every `sborn` call writes `wgt_me_born`, and `add_wgt` keeps the last value in the event file for the reweighting. The real emission relied on the Born request of its channel weight for this. `prepare_native_NLOPS_weights` now sets it explicitly. Removing any other Born request needs the same care: the integrals do not show the mistake, only the `<rwgt>` lines of the events do.

**What can change.** With several amplitude orders and without event projection (only sectors of lepton beams with initial-state radiation), the real emission now takes its weight, and its stored Born, at the α_s of the Born and not of the event. Both are valid partitions of unity. Everywhere else the results agree to rounding.

**Time**, % of the job, old and new at the same time in one Slurm job (manneback mb-cas201, Xeon 4214, `simd_256`, `vector_size` 16, two rounds):

| MC@NLO job | channel weight before | after |
|---|---|---|
| gg→tt̄j | 1.64, 1.79 | 0.76, 0.86 |
| gQ→tt̄j | 3.83, 4.15 | 1.71, 1.87 |
| gQ→e⁺e⁻j | 4.04, 3.68 | 2.29, 2.29 |

About two thirds of the gain is α_s, not the Born.

**On Turin** (MadFlame, tt̄j, `simd_512`, nic6 job 228178, both versions side by side on 16 cores each of one EPYC 9655): the channel weight goes from 3.08 to 1.06 % of the run, all α_s updates from 3.56 to 2.16 %, the Born from 4.9 to 4.5 %. So the change saves about 2 % of the run. The cross sections of the two runs are the same to the printed digits (679.6 ± 23 pb). Do not compare the total times: the virtual and the real matrix elements, untouched, took 11 to 12 % less CPU time on the cores of the new version. As in the run above, each core had two jobs.

**Checks**, old against new from the same grids (integral, 200 events; the old weights computed next to the new ones, 10⁴ to 5×10⁵ comparisons per process):

| process | exporter | weights, max. relative difference | events |
|---|---|---|---|
| gg→tt̄j `simd_256` (`vector_size` 1, 16), `simd_512` | mg7 | 3e-16 | identical |
| gQ→tt̄j (1, 16) | mg7 | 4e-16 | identical |
| gQ→e⁺e⁻j (1, 16) | mg7 | 4e-16 | identical |
| u ū→tt̄g | mg7 | 4e-16 | identical |
| u ū→tt̄g, FxFx (`ickkw=3`) | mg7 | 7e-16 | identical |
| d d̄→h g, heft (Born at the physical g) | mg7 | 0 | identical |
| u d̄→c s̄ (W resonance) | mg7 | 0 | identical |
| u ū→d d̄, QCD and electroweak orders | mg7 | 1e-15 | identical |
| u d→u d, QCD and electroweak orders | mg7 | 2e-14 | same, one `<rwgt>` number at 4e-12 |
| u ū→tt̄g | Fortran | 1e-15 | same, two events with `<rwgt>` numbers at 5e-12 |
| u d→u d, QCD and electroweak orders | Fortran | 6e-15 | same, two events with `<rwgt>` numbers at 4e-12 |

- The mixed-order Borns stop in MC@NLO today, with and without this change (`cluster_scale`: "more than one possibility for clustering", for a pair that can come from a gluon or from a photon or Z). The test copies skipped that stop, old and new alike.
- In none of these processes did the real emission have Born momenta of its own. The review of this change compared one that does, u d̄→Z c s̄: integrals and events are the same as before. Running without event projection is covered by `test_resonance_recoil.py` only.
- In that process, seed 34 stops with "Invalid resonance subtraction scales" (`fks_singular.f`). It does so without this change too (reported by the review, not investigated).
- `test_mc_history_weights.py` fails if one of the two later `set_alphaS(p)` calls in `prepare_native_NLOPS_weights`, or one of the two `wgt_me_born` assignments, is lost. Without the second call the cross section of u d̄→W⁺ changes by 0.5 % (found by the review).
- Unit tests: 3005 tests in the 157 files that cover FKS or the Born. The failures (among them eight IOTests with outdated or missing references) are the same without the change.

## The SIMD algebra

`NloBorn.cc` computed the colour and spin algebra one event at a time. `row_algebra` now does it on one register of events, always in double precision:

- **Events per step** (`nlanes`): all the lanes of a page with `FPTYPE` `d` and `m`, half of them with `v` and `f` (as many doubles as fit in a register), one without SIMD. There is one version of the algebra for every CPU backend, precision and `DUAL`.
- **Less work as well**: the Born colour matrix is applied once per helicity row (`ColorVector`), and the Born, the squares of the helicities and the spin terms all use the result. Links and spin terms are computed only if the call asks for them.
- **Bad points**: a lane with a point that is not a number, or with no event, does not change the others.

**Library**, µs per event, one pinned core, manneback mb-cas212 (Xeon 4214, job 12495007), old → new, best of 28 repetitions:

| | 1 event per call | 4 | 8 | 32 |
|---|---|---|---|---|
| gg→tt̄g `simd_256` | 58.0 → 54.6 | 18.7 → 13.7 | 18.4 → 12.9 | 18.1 → 12.9 |
| gg→tt̄g `avx512y` | 57.7 → 52.5 | 18.0 → 13.2 | 17.7 → 12.9 | 17.5 → 12.7 |
| gg→tt̄g `simd_512` | 128 → 119 | 38.8 → 34.5 | 23.6 → 17.3 | 23.2 → 17.0 |
| gQ→tt̄Q `simd_256` | 16.8 → 16.5 | 5.0 → 4.2 | 4.8 → 3.9 | 4.5 → 3.7 |
| gQ→tt̄Q `simd_512` | 41.0 → 41.8 | 12.0 → 10.5 | 6.9 → 5.3 | 6.5 → 5.0 |
| gQ→Qe⁺e⁻ `simd_256` | 8.8 → 8.7 | 2.4 → 2.3 | 2.1 → 1.9 | 1.8 → 1.7 |

At 8 events or more this is as fast as the prototype or faster. In gg→tt̄g (`simd_256`) `nloBornEvaluate` was 31 % of the library time and is now below 6.3 %. What is left is the helicity amplitudes, which recycling and the mirror reduce.

**Born, % of the job**, old and new library in the same Slurm job (12495001), two rounds with the cores swapped, `vector_size` 16:

| job | old library | new library |
|---|---|---|
| gg→tt̄j MC `simd_256` | 3.85, 3.92 | 3.11, 3.33 |
| gg→tt̄j MC `simd_512` | 3.52, 3.54 | 2.95, 2.84 |
| gQ→tt̄j MC `simd_256` | 5.12, 4.86 | 4.78, 4.59 |
| gQ→e⁺e⁻j MC `simd_256` | 4.47, 4.33 | 4.10, 4.51 (no significant change) |
| gg→tt̄j FO `simd_256` (virtual included, 96 % of this job) | 0.71, 0.68 | 0.51, 0.49 |

**Checks**

- Old against new library: every output, random points and couplings, calls of 1 to 512 events from the first call on, one output at a time, and with a placeholder point (first energy −99, as fixed order has) in the page. At most 5.5e-15 for the spin terms and 1e-15 for the others, relative to the largest entry of the output.
  - arm64, `simd_128` (and `scalar` for uū→tt̄g and u d→u d): gg→tt̄g, gu→tt̄u with and without electroweak orders, uū→tt̄g, d d̄→h g (heft), u d̄→c s̄, u d→u d and uū→d d̄ with several amplitude orders, two e⁺e⁻j Borns.
  - x86 (gcc 13.3): gg→tt̄g with `scalar`, `simd_256`, `avx512y`, `simd_512`; gQ→tt̄Q and gQ→Qe⁺e⁻.
  - `FPTYPE` `d`, `m` and `v`.
- Against the Fortran Born, through `sborn` and `sborn_sf`: Born and colour links agree to 4e-14 for uū→tt̄g (108 points, 12 links; the old library gives the same) and to 1.3e-15 for u d→u d with QCD and electroweak orders (72 points).
- Grid jobs from the same grids: 200 events byte-identical and integrals equal to 2e-15, for gg→tt̄j (`simd_256` with `vector_size` 1 and 16, `simd_512` with 16), gQ→tt̄j and gQ→e⁺e⁻j (`simd_256`, 1 and 16).
- `tests/unit_tests/iolibs/test_nlo_born_library.py` (new): u d→u d g with QCD and electroweak orders. It repeats the algebra in Python on the colour amplitudes the library returns, for the scalar and every SIMD backend of the machine, with `FPTYPE` `d` and `v`, partly filled pages and a bad point. It passes with the old code and fails when the lanes, the sign of the spin terms or the interference are broken on purpose.
- `DUAL=1` is only tested in the scalar library (`test_madmatrix_dual.py`).

## With helicity recycling

`hel_recycling_born` (`nlo_madmatrix_helicity_recycling.md`, merged as `5c574c66e4`) makes the colour amplitudes of all helicity rows at once. `row_algebra` runs on what `calculate_jamps_of_rows` returns, recycled or not, so there is one algebra and one recycling. A recycled page holds one flavour; its empty lanes are copies of its first event, and `NloBorn.cc` skips them (`eventOfLane`). Borns with several amplitude orders are not recycled.

**Library**, µs per event, Xeon 4214 (mb-cas205, job 12496233), one pinned core, best of 28 repetitions. "Before" is recycling with the scalar algebra (`5c574c66e4`):

| | flavours | n | plain, before | plain, SIMD algebra | recycled, before | **recycled, SIMD algebra** |
|---|---|---|---|---|---|---|
| gg→tt̄g `simd_256` | 1 | 1 | 56.28 | 53.99 | 22.13 | 18.91 |
| | | 8 | 18.45 | 13.34 | 9.60 | 4.52 |
| | | 32 | 17.06 | 13.11 | 9.37 | **4.27** |
| gg→tt̄g `avx512y` | 1 | 32 | 17.25 | 12.23 | 8.66 | **3.84** |
| gg→tt̄g `simd_512` | 1 | 8 | 21.70 | 13.87 | 12.04 | 4.13 |
| | | 32 | 21.37 | 13.56 | 11.70 | **3.82** |
| gQ→tt̄Q `simd_256` | 5 | 8 | 5.06 | 4.14 | 3.65 | 2.90 |
| | | 16 | 4.89 | 4.02 | 2.38 | 1.50 |
| | | 32 | 4.81 | 3.93 | 2.30 | **1.44** |
| gQ→tt̄Q `avx512y` | 5 | 8 | 4.93 | 3.96 | 3.61 | 2.86 |
| | | 16 | 4.85 | 3.80 | 2.34 | 1.47 |
| | | 32 | 4.80 | 3.72 | 2.27 | **1.42** |
| gQ→tt̄Q `simd_512` | 5 | 8 | 6.17 | 5.03 | 7.59 | *6.55* |
| | | 16 | 5.35 | 4.79 | 4.71 | 3.35 |
| | | 32 | 5.25 | 4.68 | 3.27 | **1.76** |
| gQ→Qe⁺e⁻ `simd_256` | 5 | 8 | 1.85 | 1.76 | 1.83 | 1.71 |
| | | 32 | 1.65 | 1.55 | 0.98 | **0.85** |
| gQ→Qe⁺e⁻ `simd_512` | 5 | 8 | 2.63 | 2.38 | 4.08 | *3.91* |
| | | 32 | 2.31 | 2.08 | 1.35 | **1.14** |

Together they make gg→tt̄g 4.0 times faster (`simd_256`) and 5.6 times (`simd_512`). The algebra counts for more once the amplitudes are recycled: 1.3 times without, 2.2 times with (3.1 times with `simd_512`).

**Small batches of several flavours with `simd_512`** stay slower than the plain code: 0.77 times for gQ→tt̄Q and 0.61 for gQ→Qe⁺e⁻ at n = 8 (italics), where eight events of five flavours fill five pages of eight lanes. The events go through the flavours in turn here, the worst case. Two ways out:

- **Pages of several flavours in the recycled code**: not cheap. The calls test the flavour of the page once, and the currents shared between helicities (P1N) carry one flavour for all lanes, so the generator would have to change.
- **`avx512y` for the Borns where `auto` gives `simd_512`**: one line in `resolve_nlo_born_backend`, as the Born libraries already have their own backend. On this processor `avx512y` is as fast or faster (to 1 %) for the recycled gg→tt̄g and gQ→tt̄Q at every n measured, and 2.3 times faster in the bad one (2.86 against 6.55). It is not changed here: Zen 5 has full 512-bit units and may prefer `simd_512`, and no Turin or Genoa node was free to measure it.

**In the job**, Born share of the cycles of `madevent_mintMC` (cohorts of 16, about 5e10 cycles, 2 runs each, mb-cas201, job 12496764):

| | plain, before | plain, SIMD algebra | **recycled, SIMD algebra** |
|---|---|---|---|
| gg→tt̄j `simd_256` | 3.92 | 3.32 | **2.25 %** |
| gg→tt̄j `simd_512` | 3.53 | 2.94 | **2.22 %** |
| gQ→tt̄j `simd_256` | 5.00 | 4.86 | **4.30 %** |
| gQ→e⁺e⁻j `simd_256` | 4.52 | 4.45 | **4.31 %** |

gQ→tt̄j with `simd_512`, the weak point, is **not measured in a job**: the test executable for it stops at the start ("Born support evaluation failed 3"), with the old library as well. It was put together from objects of several dates; the cause was not found. A run of `t t~ j` with this version and `simd_512` is still needed.

What is left in the quark channels is the Fortran around the library, not the library.

**Same events**: old plain and new recycled libraries give 200 of 200 byte-identical events for gg→tt̄j (`simd_256`, `simd_512`), gQ→tt̄j and gQ→e⁺e⁻j (`simd_256`) at `vector_size` 16, and for the two tt̄j channels at `vector_size` 1. The events are printed with fewer digits than the 1e-14 by which recycled amplitudes differ, so this is not a proof of identical bits.

**Complete launch** on this Mac: `p p > t t~ j [LOonly=QCD]`, grouped, `vector_size = 8`, fixed number of points, one core, `hel_recycling_born` `False` and `True`. The launch pass recycles 7 of 7 Borns in 20 s, and the 8 channels agree to 1.6e-12.

**Checks**

- Four libraries (plain and recycled, algebra before and after) for the same points, every output, calls of 1 to 512 events that go through all the flavours, a placeholder point in the page, one output at a time. Relative to the largest entry of the output, against the plain library with the old algebra:
  - new algebra, plain: at most 1e-15 (spin terms 5.5e-15);
  - recycled, either algebra: at most 4e-14 for single colour amplitudes and 2e-14 for all other outputs.
  - arm64, `scalar` and `simd_128`: gg→tt̄g, gQ→tt̄Q, QQ̄→tt̄g, gg→gg, gQ→Qg, QQ→QQ (25 flavours), QQ̄→QQ̄ (45 flavours); `simd_128` only: gg→QQ̄, Q̄Q̄→Q̄Q̄. Also `FPTYPE=v` and `m` for gQ→tt̄Q: 7e-6 for `v`, whose amplitudes are in single precision.
  - x86, `simd_256`, `avx512y`, `simd_512`: gg→tt̄g, gQ→tt̄Q; `simd_256` and `simd_512`: gQ→Qe⁺e⁻, and QQ→QQ and QQ̄→QQ̄ (recycled with the new algebra only).
- `test_nlo_born_library.py` has a second test: q q→q q g with q = u, d in QCD, without and with recycling. It fails if the lanes of a sorted page are mixed up on purpose.
- `test_nlo_hel_recycling.py` and the acceptance test `test_grouped_qcd_ttx_madmatrix_simd_hel_recycling` (against Fortran) pass.

## Where the Born time goes

`perf` on real grid jobs, one channel each, manneback mb-cas203 (Xeon 4214), `vector_size` 16. MC = MC@NLO, FO = fixed order. The last nine columns are % of the Born.

| job | Born, % of job | library: amplitudes | library: colour, links, spin, output | library: set-up | loader: dispatch, copies | lookup: hash, compare | lookup: provider copy, rescale | lookup: request, checks, result | `sborn` wrappers | prepare stage |
|---|---|---|---|---|---|---|---|---|---|---|
| gg→tt̄j MC `simd_256` | 5.0 | 29.6 | 12.4 | 0.9 | 0.7 | 11.4 | 12.7 | 16.8 | 13.7 | 1.7 |
| gg→tt̄j MC `simd_512` | 4.8 | 24.7 | 15.4 | 0.9 | 1.4 | 10.4 | 13.7 | 16.0 | 16.2 | 1.4 |
| gQ→tt̄j MC `simd_256` | 7.9 | 12.9 | 3.2 | 1.1 | 1.0 | 15.9 | 16.3 | 26.2 | 21.7 | 1.7 |
| gQ→e⁺e⁻j MC `simd_256` | 7.0 | 9.5 | 2.9 | 1.6 | 2.1 | 13.4 | 18.2 | 27.9 | 20.0 | 4.4 |
| gg→tt̄j FO `simd_256` | 16.5 | 45.8 | 23.1 | 1.1 | 1.1 | 6.0 | 6.5 | 7.4 | 8.9 | – |
| gQ→e⁺e⁻j FO `simd_256` | 13.0 | 15.1 | 4.1 | 2.6 | 3.5 | 19.9 | 15.8 | 20.3 | 18.6 | – |

The same split of a colleague's complete MC@NLO runs (MadFlame profiles; Xeon Gold 6530, `simd_512`, `vector_size` 8, all channels):

| | tt̄ | tt̄j | Drell–Yan | e⁺e⁻j |
|---|---|---|---|---|
| Born, % of the grid jobs | 7.1 | 7.3 | 5.3 | 8.3 |
| library, % of the Born | 13 | 30 | 12 | 11 |
| lookups, % of the Born | 65 | 48 | 62 | 63 |
| `sborn` wrappers, % of the Born | 18 | 18 | 17 | 18 |

(MadFlame's own "Born, counterterms" box is larger, 8.2 % for tt̄j: it also counts subtraction code.)

Why lookups cost so much:

- **There are many.** Per computed Born: 41 (gg→tt̄j), 51 (gQ→tt̄j), 14 (e⁺e⁻j), one per sector, colour link and counterterm that asks.
- **Each one does everything.** It captures and compares the model state, resets a result structure, hashes and compares the momenta, rescales all orders, diagrams and flows, and copies them to commons, even for one colour link. In gg→tt̄j a lookup costs about 0.4 µs, 0.6 µs with its wrapper; computing the Born costs 17 µs.
- **`include_multichannel_enhance` asks three times per FKS sector** (`imode` 4, 3, 2) for the same ratio of diagram weights. It holds 27 % (tt̄j) and 43 % (e⁺e⁻j) of the Born time in the colleague's runs.

Computed but not used:

- 14 % of the prefetched Borns in gg→tt̄j, 4 % in gQ→tt̄j, 28 % in e⁺e⁻j (MC@NLO). None at fixed order.
- The library computes every output on every call. The diagram weights cost 1.3 of 18 µs (gg→tt̄g).

## How full the pages are

Library calls of the Born provider of the channel, `simd_256` build. The calls depend on `vector_size`, not on the backend. A page has 4 lanes with `simd_256` and `avx512y`, 8 with `simd_512`. The fill is computed from the mean number of events per call, so it is approximate at fixed order.

| job | `vector_size` | events per call | fill, 4 lanes | fill, 8 lanes | CPU s of the job |
|---|---|---|---|---|---|
| gg→tt̄j MC | **1 (default)** | 1 | 25 % | 12.5 % | 6.23 |
| | 8 | 16 | 100 % | 100 % | 3.60 |
| | 16 | 32 | 100 % | 100 % | 3.43 |
| | 32 | 63.5 | 99 % | 99 % | 3.49 |
| gQ→tt̄j MC | 1 / 8 / 16 / 32 | 1 / 16 / 32 / 63.5 | 25 / 100 / 100 / 99 % | 12.5 / 100 / 100 / 99 % | 2.55 / 1.71 / 1.65 / 1.68 |
| gQ→e⁺e⁻j MC | 1 / 8 / 16 / 32 | 1 / 15.8 / 31.6 / 63.3 | 25 / 99 / 99 / 99 % | 12.5 / 99 / 99 / 99 % | 1.87 / 1.56 / 1.49 / 1.48 |
| gg→tt̄j FO | 1 / 8 / 16 / 32 | 1 / 10.1 / 19.1 / 37.3 | 25 / 84 / 96 / 93 % | 12.5 / 63 / 80 / 93 % | 1.11 / 0.74 / 0.65 / 0.64 |
| gQ→e⁺e⁻j FO | 1 / 8 / 16 / 32 | 1 / 12.1 / 22.1 / 42.2 | 25 / ~90 / 92 / 96 % | 12.5 / 75 / 92 / 88 % | 0.83 / 0.76 / 0.67 / 0.66 |

The CPU column is one run each, start-up included, and also contains the batching of the reals. It shows the trend only.

- **Default:** `vector_size = 1`, a hidden parameter (`madgraph/various/banner.py`). Every Born is then evaluated alone.
- **An empty lane costs nearly as much as a full one.** One event alone takes 58 µs with `simd_256`, against 17 µs per event on full pages; 115 against 21 µs with `simd_512`.
- **Larger cohorts bring nothing more**: from 8 to 32 events per call today's library gains 0–2 %. Flavours can already share a page (not with recycling, which needs one flavour per page). Merging draws, sectors or flavour rows is therefore not worth doing for the Born.

## What the library can gain

µs per event, one pinned core, all outputs, all variants in the same job, Xeon 4214, 8 events per call, gg→tt̄g:

| | `simd_256` | `avx512y` | `simd_512` |
|---|---|---|---|
| today | 18.2 | 18.0 | 24.1 |
| fast-math only | 17.2 | 16.1 | 19.2 |
| SIMD algebra | 13.7 | 13.1 | 14.1 |
| parity mirror | 12.5 | 12.0 | 15.3 |
| SIMD algebra + mirror | 7.5 | 7.4 | 7.7 |
| recycling over all helicities | 9.2 | 9.1 | 11.6 |
| SIMD algebra + recycling over all | 4.8 | 4.5 | 4.4 |
| **SIMD algebra + mirror + recycling** | **3.4** | **3.3** | **3.3** |

Repeated in a second job with the final code, today → all three, at 1 / 4 / 8 / 16 / 32 events per call:

- `simd_256`: 58.1 / 18.6 / 17.2 / 17.0 / 17.1 → 13.1 / 3.3 / 3.1 / 2.9 / 2.9
- `simd_512`: 115 / 34.9 / 21.6 / 21.4 / 21.3 → 24.5 / 6.2 / 3.2 / 3.0 / 2.9

Other Borns, `simd_256`, 8 events per call:

- qq̄→tt̄g: 5.0 → 2.4 with SIMD algebra and mirror. Recycling was not built for it.
- e⁺e⁻j: 1.7–1.9 → 1.6–1.8 with SIMD algebra, the only part built: a few per cent, close to the noise.

The three parts:

1. **SIMD algebra.** `event_algebra` in `backend/common/NloBorn.cc` works lane by lane in scalar code. On whole pages most of its cost disappears.
2. **Parity mirror.** Phase 3c could not use the C-parity dedup, because the spin terms need the relative phase of the two rows. That phase turns out to be trivial: A_j(−h) = η(h)·conj(A_j(h)), with η = ±1 independent of the momenta. The prototype learns η on the first page and computes all rows if the relation does not hold there. A check of every lane on 1,500 fixed-order and 1,000 MC@NLO pages of gg→tt̄g found no failure. It does not apply to parity-violating Borns (W, Z).
3. **Helicity recycling.** With the mirror, the recipe written today (dedup representatives only) is enough; none over all helicities is needed. (This was written before the recycling was merged.)

Today `simd_512` is slower than `simd_256` on this CPU. With the prototype they are equal.

**Floating-point type** (today's code, gg→tt̄g, 32 events per call):

| `FPTYPE` | `simd_256` | `simd_512` | largest relative difference to `d` |
|---|---|---|---|
| `d` | 17.0 | 21.0 | – |
| `m` | 18.0 | 20.9 | 5e-16: the Born algebra stays in double, nothing is gained |
| `v` | 11.9 | 15.1 | 1.2e-6 (Born), 1.4e-6 (links), 6e-6 (spin terms) |

`v` gains less than SIMD algebra with the mirror, and its error enters terms that must cancel against the real in the singular limits. Its effect on the subtraction was not tested. Fast-math gains 5–20 % on today's code and lowers the agreement to 1.5e-13. Neither is needed.

## In real jobs

Born, % of the job. "One weight" evaluates the channel weight of `include_multichannel_enhance` once per sector. "Direct" reads the cached Born without the general lookup, on top of "one weight". "Library" is the prototype above (gg→tt̄g with all three parts, quark Borns of tt̄j without recycling, e⁺e⁻j SIMD algebra only). All numbers of a line come from the same job on the same node.

| job | today | one weight | one weight + library | direct | direct + library |
|---|---|---|---|---|---|
| gg→tt̄j MC `simd_256`, job 1 | 5.39 | 4.73 | 3.26 | | |
| gg→tt̄j MC `simd_256`, job 2 | 4.99 | | | 3.69 | **2.09** |
| gg→tt̄j MC `simd_512`, job 1 | 4.55 | 4.40 | 2.67 | | |
| gg→tt̄j MC `simd_512`, job 2 | 4.75 | | | 3.52 | **2.11** |
| gQ→tt̄j MC `simd_256` | 7.88 | 6.96 | 6.51 | | 4.1 (estimated) |
| gQ→e⁺e⁻j MC `simd_256` | 7.00 | 6.50 | 5.99 | | 4.1 (estimated) |
| gg→tt̄j FO `simd_256`, library only | 16.50 | | | | 7.89 (no direct lookup) |

The same variant moves by up to 0.4 points between jobs, so differences of that size are not significant.

Estimates divide the lookups by 2.75 and multiply the wrappers by 0.87, the factors measured in gg→tt̄j.

### Ratio of real to Born

Time in the real library over all Born time, same jobs:

| gg→tt̄j | today | direct | library | direct + library |
|---|---|---|---|---|
| MC `simd_256` | 4.8 | 6.7 | – | **12.2** |
| MC `simd_512` | 4.4 | 6.0 | – | **10.2** |
| FO `simd_256` | 1.9 | – | 4.3 | – |

In quark channels the ratio is lower (1.8 today for gQ→tt̄j): their reals are cheap and their Born time is lookups. If the reals become faster too, the ratio falls again without the Born being worse.

### Lower bound for a full tt̄j run

**Estimated** from the colleague's run (all channels, Born 7.3 % of the grid jobs):

| applied | Born, % of the grid jobs |
|---|---|
| today | 7.3 (measured) |
| library (3–5 times faster over all channels) | 5.6–5.9 |
| direct lookup | 4.9 |
| both | 3.2–3.5 |
| both, with 0.1 µs per lookup including its wrapper | 1.6–1.9 |

The last line is the floor of these options. It needs a lookup by handle rather than by momenta.

## Options, ranked

| | option | gain | work | risk | touches |
|---|---|---|---|---|---|
| 1 | **Direct lookup** (implemented, see above). As studied: keep the cache entry with the draw and its sector, read only what the caller asked for, no model-state capture, reset or copy per call | Born −26 % in gg→tt̄j (measured); about −40 % in gQ→tt̄j and e⁺e⁻j, −55 to −65 % at the floor (estimated) | medium | medium: the entry must be dropped when momenta, flavour, model or α_s change. Byte-identical events test it well | `born_support.py`, `mc_born_madmatrix.f90`, `boost_to_frame.f` |
| 1a | **One channel weight per sector** (implemented, see above) | 0.9–2.2 % of the job (measured) | small | low | `fks_singular.f` |
| 2 | **SIMD algebra** in the Born library (implemented, see above) | gg→tt̄g library 1.4 times faster (measured) | small to medium | low | `NloBorn.cc` |
| 3 | **Parity mirror** | a further 1.8 times (measured), QCD-like Borns only | small once 2 is done | low to medium: see "Traps" | `NloBorn.cc` |
| 4 | **Recycling** for NLO Borns (implemented and merged, `hel_recycling_born`, see above) | a further 3.1 times for gg→tt̄g on top of 2 (measured, `simd_256`) | done | one flavour per page: slower than plain with `simd_512` in small batches of several flavours | `madmatrix/nlo_hel_recycling.py`, `SigmaKin.cc`, `NloBorn.cc` |
| 5 | **Default `vector_size`** of 8 or 16 | none for those who set it. Otherwise the largest: the gg→tt̄j job is 1.8 times faster, mostly from the reals (measured, one run) | very small | the events of a given seed change | `banner.py` or the run interface |
| 6 | Fast-math, `FPTYPE=v` | 1.05–1.5 times on today's library (measured) | small | accuracy of the subtraction | not recommended |
| 7 | Outputs on demand, larger cohorts, merged flavour rows | 7 % / 0–2 % / none on the library | medium | low | not recommended |

Options 2–4 matter most at fixed order and in gluon channels.

## Recommendation

1. **Direct lookup first** (1): done. **1a: done** too. It removes requests instead of making them cheaper.
2. **SIMD algebra** (2) and **recycling** (4): done, and they work together. **The mirror** (3) is next. Its gain was measured on the plain library and has to be measured again on the recycled one.
3. **Choose the Born backend on AVX-512**: measure `avx512y` against `simd_512` on Genoa and Turin before `hel_recycling_born` becomes the default.
4. **Decide the default `vector_size`** (5) together with making `--me_exporter=mg7` the default. Without it, users get none of the batching.

## Checks of the prototype

- **Pointwise**, prototype against today's MadMatrix library, 1,536 points, every output: max 1.5e-14 for gg→tt̄g (`simd_256`, `simd_512`), 4.4e-16 for qq̄→tt̄g (`simd_256`), identical for e⁺e⁻j (`simd_256`). Not compared with the Fortran Born directly; today's library was, in phase 3c.
- **Grid jobs**: with "direct" or "one weight" alone, the printed results agree to 15–16 digits. With the library, integrals agree to about 1e-15 relative (MC@NLO, and gg→tt̄j at fixed order).
- **Events**, 200 per case, byte-identical to today's: gg→tt̄j `simd_256` and `simd_512` (direct + library), gQ→tt̄j and e⁺e⁻j `simd_256` (one weight + library).
- **Not done** for the library prototype: processes with several amplitude orders, GPU, arm64, the subtraction limits with `FPTYPE=v`.

## Traps for the implementation

- **Placeholder lanes.** At fixed order a page can hold a lane that is not a phase-space point (first energy −99, NaN amplitudes). The first mirror prototype learned η from such a lane, rejected the mirror and fell back to the slow path with no visible sign but the time. Skip lanes and rows whose square is zero or not finite, and report when the mirror is off.
- **Later pages of the first call** must already use the representatives learned on its first page. The prototype first missed that: the grid job moved by 1e-3 while the pointwise test passed. Compare from the first call on.
- **Common library.** Two outputs can use the same name for `libmadmatrix_common`. A Born library linked to that of another process crashed or gave wrong results.

## Prototype and reproduction

- Shared notes folder of this session group, `born-simd-kit/`: `born-simd-prototype.patch` (applies to `3b366fb86f`; macros `NB_VEC`, `NB_MIRROR`, `NB_HR`, off by default; also "one weight" in `fks_singular.f`), `kit/fast/` (the first direct lookup, by hand for gg→tt̄g; superseded by the implementation), and the build, timing and profiling scripts.
- manneback: `/globalscratch/ucl/cp3/omatt/bornsimd`.
