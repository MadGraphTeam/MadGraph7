# Batched Borns for MC@NLO event generation (mg7 NLO outputs)

Item 6 of `dev/notes/nlo_madmatrix_born_phase3c.md`: an MC@NLO run of an output made with `--me_exporter=mg7` evaluates the Borns of a cohort in one library call per provider, as a fixed-order run does. Before, each Born was evaluated alone, one SIMD page per point.

Base: `601776d12b`. The benchmark kit is outside the repository.

## What an MC@NLO draw asks for

A draw (one MINT point of one lane) makes 25 (Drell-Yan) to 111 (tt̄j) Born requests. With the default `MCExplicitKLSum = .false.` they ask for two points only:

- the n-body Born momenta;
- the same momenta turned about the y axis (x and z change sign), which the MC counterterms take in the sectors with `j_fks=2` (`get_mbar`, now `mbar_born_momenta`).

Both depend on the Born coordinates of the draw, its FKS group and its integration channel. They depend on no Born value, so they are known before the draw starts. This is why a stage before the draws is enough, and why no suspension point was added to `sigintF_advance`.

## The prepare stage

`prepare_native_borns` (`mc_native_cohort.f90`) runs once per cohort, before any draw starts:

1. choose the FKS group of every draw, in the order of the draws (`choose_native_group`);
2. for each distinct sector and integration channel, select the sector once, sample the Born point of each of its draws and record its Born, and its EW Sudakov amplitudes if any (`enter_native_born_sector`, `sample_native_born`);
3. select the first sector of the group with `j_fks=2`, if any, and record the turned Borns (`native_mbar_sector`, `record_native_mbar`);
4. evaluate what was recorded, one library call per provider (`born_prefetch_dispatch`, the call of the fixed-order prefetch).

The draws then run as before. They find their Borns in the cache of `mc_born_madmatrix`; a Born that the stage missed is evaluated alone, so a miss costs time and never changes a result.

Choices:

- **Sector by sector, not draw by draw.** Selecting a sector for a lane costs as much as a Born or more (a full lane switch: 8 µs per draw for Drell-Yan, 37 for Z+jet, 77 for tt̄j). Draws of one sector share one selection, and no lane is parked or activated.
- **The sampled Born point is kept** in the draw (`point%outer%born`) and `generate_born_contribution` reuses it, so sampling moves and is not done twice. The first fold renews its `native_epoch`, which every selection of a sector increases in a grouped output.
- **The group is always chosen by the stage**, whatever evaluates the Borns, so that batching changes no random number.

### Random numbers

With more than one FKS group, the group draws of a cohort now come before the flow draws of its lanes. At `vector_size` > 1 the events of a given seed therefore differ from those of the previous code. At `vector_size` 1 (no cohort) they are byte-identical to it.

Without virtual and real parts (`abrv='born'`), the group draw also comes before the three flat radiation numbers of the draw. Decisions recorded (`MG7_MC_DECISIONS`) at `vector_size` 1 or with the previous code can therefore not be replayed there at `vector_size` > 1: the replay does not stop, but gives other grids.

### Switch and counters

- `MG7_MC_BORN_PREFETCH=0` leaves out sampling, recording and dispatch. The events are the same, byte for byte.
- Each job prints the Born counters of the fixed-order runs at its end (`MG7 NLO Born ...`): lookups, hits, `evaluated alone`, prefetched, prefetched and used, prefetched unused, library calls.
- The stage is charged to `Phase_space` and `Born_matrix_elements` in the timing report (`timing_begin_stage`).

### Not batched

- `vector_size` 1, the run-card default: there is no cohort.
- A Born evaluated at the physical g (`running.py` parameters, or couplings that do not scale as g**QCD, as in heft). Its key needs the scales, which are set later in the draw. It is evaluated alone, as in fixed order.
- `MCExplicitKLSum = .true.` (`FKS_params.dat`): the native histories take Borns at other recoil momenta, and from other providers. The stage records none of these, so most Borns are still evaluated alone (gg→tt̄ grid set-up, 8 lanes: 69,795 alone, 5,376 prefetched) and the gain is small.
- Extra counterterms: MC@NLO matching with them stops, as before.
- Outputs with the Fortran exporter: `born_prefetch_available()` is false; only step 1 runs.

## Cheaper repeated lookups

For Drell-Yan (`simd_256`, 8 lanes) `sborn_frame` took 13.3 % of an integration job, of which 6.9 % was the evaluation. The other 6.4 % was spent on requests whose answer was known:

- `sborn` keeps the result of its last request and takes it again when the momenta, the model state and the sector are the same (`born_answers`), except in record mode. About 40 % of the Drell-Yan requests stop there.
- A colour link (`sborn_sf`, `request%links_only`) no longer rebuilds the Born, its channel weights and its flows.
- `born_evaluate` checks a request against constants instead of filling a `BornMetadata`, which allocated memory at each request.

The first two apply to mg7 outputs only. A Fortran provider counts its requests to learn its helicities, and its generated files stay as they were.

## Checks

CascadeLake nodes (Xeon 4214), 13 TeV, seed 42, no shower, 1000 or 2000 events. The md5 is that of the event file without its header.

**Batching on and off** (`MG7_MC_BORN_PREFETCH`), same `vector_size`, byte-identical events:

| Output | Lanes | md5 | Widths |
|---|---|---|---|
| pp→e⁺e⁻, grouped | 8 | `481f4e542fe5` | 256, 512 |
| pp→e⁺e⁻, grouped | 32 | `9b89bc2bd60d` | 256 |
| pp→e⁺e⁻, physical flavours | 8 | `48abc292ba62` | 256 |
| pp→e⁺e⁻j, grouped, mixed flavours | 8 | `a8cacfeb92d4` | 256, 512 |
| pp→W⁺j, grouped, mixed flavours | 8 | `b10efcfb6e27` | 256, 512 |
| pp→tt̄, grouped | 8 | `6009c01a1d30` | 256 |
| uū→tt̄ with `--ewsudakov` | 8 | `89ec848f5cae` | 256 (on and off), 512 (on) |
| gg→Hg, heft, `[LOonly=QCD]` (physical g) | 8 | `054b57601d8e` | 256 (on and off), 512 (on) |
| pp→tt̄j, grouped, mixed flavours | 8 | `21f421e89690` | 256 (on and off), 512 (on) |

The events do not depend on the SIMD width either. Every output ran with batching on in the final code; part of the runs with batching off, among them those with `simd_512`, were made before the cheaper lookups were added, which changed no md5.

**Against the previous code:**

- `vector_size` 1: byte-identical events for pp→e⁺e⁻ (`4fc4be12d603`) and uū→tt̄ with `--ewsudakov` (`393edfcaaf0f`).
- `vector_size` 8, where the order of the random numbers changed: the new code replays the decisions of the previous one (`MG7_MC_DECISIONS`), with the same integration grids and results, in both P directories of pp→e⁺e⁻ and all six of pp→e⁺e⁻j (at least a million decisions each).
- Fixed order, `vector_size` 1 and 8 for pp→e⁺e⁻ and 8 for pp→e⁺e⁻j: byte-identical grids and results.

**Against `--me_exporter=fortran`:**

- pp→e⁺e⁻ and pp→tt̄, 8 lanes, 2000 events: the same events (particles, colours, helicities). The largest relative differences are 8e-6 in a momentum, 2e-5 in a scale and 5e-6 in a weight, because the adaptive grids amplify rounding. For pp→e⁺e⁻ at `vector_size` 1, where the events are those of the previous code, the momenta differ by up to 1.6e-6.
- gg→Hg, 1000 events: the same events, momenta to 4e-15.
- pp→e⁺e⁻j: mg7 replays the decisions of the Fortran output in all six P directories, and the integrals agree to 7e-7.
- uū→tt̄ with `--ewsudakov`, previous code, with the helicity sampling of the Fortran (`sud_mc_hel`) off: the same integrals to 1e-9 with the same seed, at 1 and 8 lanes. The new code gives the integral of the previous one to every digit when both replay the decisions of the Fortran.

**uū→tt̄ `[QCD]` alone has no finite cross section**, so only runs with the same random numbers can be compared for it, as above. The collinear limit of `u g > t t~ u` needs the Born `g g > t t~`, which this process does not contain, and it is integrated without subtraction. Independent runs therefore scatter far beyond their errors, with both exporters, with the previous code, at fixed order and without `--ewsudakov`: here 109.3 ± 2.6 pb (mg7, 8 lanes), 147.3 ± 4.4 (mg7, 1 lane, previous and new code) and 146.3 ± 3.8 (Fortran, 8 lanes). For a check with independent random numbers use the full `p p > t t~ [QCD] --ewsudakov`, which converges.

**Borns evaluated alone**, sum over the grid jobs of a run (8 lanes):

| Output | Alone, off | Alone, on | Prefetched | of which unused | Library calls, off → on |
|---|---|---|---|---|---|
| pp→e⁺e⁻ | 411,649 | 0 | 470,528 | 65,815 | 411,649 → 29,410 |
| pp→e⁺e⁻j | 3,095,338 | 0 | 4,142,686 | 1,090,980 | 3,095,338 → 261,312 |
| pp→W⁺j | 1,124,007 | 0 | 1,284,128 | 186,121 | 1,124,007 → 80,302 |
| pp→tt̄j | 7,445,935 | 0 | 8,115,230 | 860,615 | 7,445,935 → 510,862 |
| pp→tt̄ | 270,236 | 0 | 270,172 | 0 | 270,236 → 16,913 |
| uū→tt̄, EW Sudakov | 693,818 | 0 | 693,806 | 0 | 693,818 → 57,820 |
| gg→Hg, heft | 180,500 | 180,500 | 0 | 0 | unchanged |

An unused Born belongs to a draw that fails the Born cuts, or whose counterterms do not ask for the turned Born.

## Timing

Grid set-up jobs, one core each, before (`601776d12b`) and after; `perf stat` user counts. Instructions repeat to better than 0.1 %, cycles to 1-5 %. The CPU time is noisier, since the nodes are shared; that of pp→tt̄j with `simd_256` is from a separate run of three repetitions.

| Output | SIMD | Lanes | Instructions | Cycles | CPU time per draw |
|---|---|---|---|---|---|
| pp→e⁺e⁻ | 256 | 8 | -6.3 % | -10.0 % | 127 → 115 µs (-9 %) |
| pp→e⁺e⁻ | 256 | 32 | -6.7 % | -9.3 % | 123 → 111 µs (-9 %) |
| pp→e⁺e⁻ | 512 | 8 | -7.1 % | -8.2 % | 205 → 188 µs (-9 %) |
| pp→e⁺e⁻ | 512 | 32 | -7.6 % | -7.4 % | 186 → 160 µs (-14 %) |
| pp→e⁺e⁻j | 512 | 8 | -2.7 % | -3.7 % | 587 → 532 µs (-9 %) |
| pp→e⁺e⁻j | 512 | 32 | -3.8 % | -5.8 % | 524 → 429 µs (-18 %) |
| pp→e⁺e⁻j | 256 | 8 | -1.9 % | -2.4 % | 332 → 325 µs (-2 %) |
| pp→e⁺e⁻j | 256 | 32 | -2.9 % | -3.9 % | 323 → 310 µs (-4 %) |
| pp→tt̄j | 256 | 8 | -2.3 % | -2.8 % | 1747 → 1698 µs (-3 %) |
| pp→tt̄j | 256 | 32 | -2.3 % | -3.3 % | 1660 → 1604 µs (-3 %) |
| pp→tt̄j | 512 | 8 | -2.8 % | -3.8 % | 2495 → 2282 µs (-9 %) |
| pp→tt̄j | 512 | 32 | -2.8 % | -1.9 % | 2304 → 2080 µs (-10 %) |

- The cheaper lookups alone (batching off) save 0.2-2.5 % of the cycles; the rest is the batching.
- At `simd_512` the CPU time drops more than the cycles, also when repeated: the core runs at a higher clock. The likely cause is that fewer 512-bit instructions run; it was not measured separately.
- At `vector_size` 1 only the cheaper lookups act: pp→e⁺e⁻ takes 127 → 122 µs per draw (one run of three repetitions).
