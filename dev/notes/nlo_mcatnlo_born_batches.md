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

1. make the random choices of every draw, in the order of the draws: its FKS group (`choose_native_group`), the order of its s-channel masses (`draw_native_order`) and the uniforms of its virtual (`native_virtual_draws`), then park the draw with them;
2. for each distinct sector and integration channel, select the sector once, sample the Born point of each of its draws and record its Born, and its EW Sudakov amplitudes if any (`enter_native_born_sector`, `sample_native_born`);
3. select the first sector of the group with `j_fks=2`, if any, and record the turned Borns (`native_mbar_sector`, `record_native_mbar`);
4. evaluate what was recorded, one library call per provider (`born_prefetch_dispatch`, the call of the fixed-order prefetch).

The draws then run as before. They find their Borns in the cache of `mc_born_madmatrix`; a Born that the stage missed is evaluated alone, so a miss costs time and never changes a result.

Choices:

- **Sector by sector, not draw by draw.** Selecting a sector for a lane costs as much as a Born or more (a full lane switch: 8 µs per draw for Drell-Yan, 37 for Z+jet, 77 for tt̄j). Draws of one sector share one selection, and no lane is parked or activated.
- **The sampled Born point is kept** in the draw (`point%outer%born`) and `generate_born_contribution` reuses it, so sampling moves and is not done twice. The first fold renews its `native_epoch`, which every selection of a sector increases in a grouped output.
- **The random choices are always made by the stage**, whatever evaluates the Borns, so that batching changes no random number.

### Random numbers

With more than one FKS group, the group draws of a cohort now come before the flow draws of its lanes. At `vector_size` > 1 the events of a given seed therefore differ from those of the previous code. At `vector_size` 1 (no cohort) they are byte-identical to it.

Without virtual and real parts (`abrv='born'`), the group draw also comes before the three flat radiation numbers of the draw. Decisions recorded (`MG7_MC_DECISIONS`) at `vector_size` 1 or with the previous code can therefore not be replayed there at `vector_size` > 1: the replay does not stop, but gives other grids.

### The order of the s-channel masses

A Born with two independent s-channel branchings (at least four final-state particles: `w+ w- h h`, `l+ l- l+ l-`) can generate their masses in more than one order. `sChan_order` (`setcuts.f`) picks one at random at the first Born point of a draw. Two orders give two different Born points for the same integration variables, so every Born of a draw must use the same one.

Until this was fixed, the stage sampled the Borns with the order of whichever draw was active, and parked no draw. The n-body sector then reused the Born of the stage, and the next FKS sector drew another order: MC@NLO runs at `vector_size` > 1 stopped with "Incompatible Born points in FKSExplicitSum". Now:

- The order is a choice of the draw, made in step 1 (`draw_schannel_order`, `genps_fks.f`). A Born with one order takes no random number.
- It is drawn from the Born tree of this subprocess, which is the same in all its sectors. The tables of the Born trees (`c_configurations`, configuration 0) follow the active native context, though, and in a grouped output that can be the Born of another subprocess: a native history or a loop over all FKS configurations leaves it active. `draw_schannel_order` therefore activates the local context if another one is active. Otherwise it costs one comparison, and no sector is selected for the draw.
- `sChan_order` stops when no branching is ready. A complete tree always has one, so only a wrong tree gets there. It used to print an error and go on with an unset entry.
- The draw is parked with its choices, and activated again before its Born is sampled. The same holds for the record pass of the virtuals.
- Drawing it in step 1, not when the Born is sampled, is what keeps the events the same with `MG7_MC_BORN_PREFETCH=0`.
- At `vector_size` 1 the first Born point still draws it, so nothing moves there.

The rest of the state of a draw that the passes of the stage read or change:

| State | Why it is safe |
|---|---|
| `new_point` | parked and activated with the order; it also tells the integrand to reset the cuts, and a fresh draw has them reset |
| random numbers | the passes draw none: the group, the order and the uniforms of the virtual are drawn in step 1. The flat radiation variables of `abrv='born'` are drawn by the draw itself, and no recorded Born depends on them |
| Born momenta (`p_born`, `p_born_l`) | set again from the draw's own point by each sector; `sum_born` is compared in each |
| `fks_born_matches` | compares coordinates, sector, channel and cuts, not the order. This is enough because the order cannot change within a draw, and a Born is never kept from one draw to the next |

The fixed-order prefetch had the same defect without the stop: `fo_prefetch_draw` drew an order, and the integrand drew another. Its n-body Born then differed from the recorded one, which was wasted, and from the Born of the real point it reused. `evaluate_fo_cohorts` now keeps the order with the lane, and `fo_prefetch_draw` draws it whether it records or not.

Not covered: a real-channel job (`real_channel_type` 1) draws a new order at each call of `sample_real_channel`, so its prefetch pass and its integrand can still sample two different real points when the real tree has two orders. This would cost time, not change a rate. It was read in the code, not measured.

**Checks** (base `11cfd52f47`, manneback, `simd_256`, 13 TeV, grouped outputs, 10,000 events or 20,000 for the single-order processes; events compared without their header).

| Check | Result |
|---|---|
| pp→W⁺W⁻hh, MC@NLO, 16 lanes, before | stops in seconds (seed 42) |
| the same, after | 9.437e-06 ± 3.0e-08 pb (seed 42), 9.486e-06 ± 3.2e-08 (seed 43) |
| 1 lane, after | 9.456e-06 ± 3.3e-08 pb (seed 43), the digits of the previous code and of the Fortran output (both from earlier runs) |
| `MG7_MC_BORN_PREFETCH=0`, 16 lanes | byte-identical events, seeds 42 and 43 |
| `MG7_MC_VIRTUAL_PREFETCH=0`, 16 lanes | byte-identical events, seed 42 |
| four leptons (l = e, μ), 16 lanes, after | completes, 7 seeds; see below |
| the same with `MG7_MC_BORN_PREFETCH=0` | byte-identical events, seed 42 |
| pp→e⁺e⁻ and pp→tt̄, MC@NLO, 16 lanes and 1 lane, before and after | byte-identical events (seed 42) |
| the same, 16 lanes, `MG7_MC_BORN_PREFETCH=0`, after | byte-identical events |
| the same, fixed order, 16 lanes, before and after | the same results in every job |

Time of one grid job at 16 lanes, user instructions, before and after: pp→e⁺e⁻ +0.47 % (3 repetitions each), pp→tt̄ +0.03 % (3 each). This is the cost of parking and activating each draw once more. Cycles scatter by 1-2 % between repetitions, and are between -0.5 % and +1.1 % in the pairs.

Fixed order, pp→W⁺W⁻hh, 16 lanes, sum over the jobs of a run:

| | Before | After |
|---|---|---|
| Cross section (pb) | 9.493e-06 ± 2.8e-08 | 9.492e-06 ± 3.6e-08 |
| Borns evaluated alone | 1,808,768 | 0 |
| Prefetched Borns unused | 0 of 10,431,416 | 0 of 17,603,512 |
| Prefetched virtuals unused | 29,028 of 237,968 | 0 of 407,098 |

The two runs have different numbers of jobs and points (32 and 48 jobs), so their times cannot be compared.

`tests/unit_tests/fks/test_schannel_order.py` runs the scheduler, the MINT module and the Born sampler of the template on a 2→4 Born with two independent pairs. With the previous `mc_native_cohort.f90` or `mint_module.f90` it fails with "Incompatible Born points". It also makes the Born of another subprocess active before each draw, with another tree or none; `draw_schannel_order` of `9c4b2f3f13` fails there.

Four leptons: the mean of seven seeds (42 to 48) is 2.410e-02 ± 0.5e-04 pb (χ² 12.9 for 6 degrees of freedom), that of 12 Fortran runs (grouped and ungrouped) 2.419e-02 ± 0.3e-04 (16.3 for 11), 1.7 standard deviations higher.

**The first cohort of a grouped output.** The first version of this change (`9c4b2f3f13`) read the tree of whatever Born was active. In MC@NLO, `find_iproc_map` loops over all FKS configurations at the first call of the integrand, and in a grouped output it returned with the last one active, which can be the Born of another subprocess. It now selects a local sector at its end, and `draw_schannel_order` does not rely on it. pp→tt̄j, grouped, 16 lanes, grid set-up jobs of 2 iterations of 1,000 points; `gg→tt̄g` has 15 channels, the other Borns 5:

| Channels | `9c4b2f3f13` | Now |
|---|---|---|
| `gg→tt̄g` 8, 10 | "ERROR in sChan_order 0" for the 16 draws of the first cohort, then goes on | the same result, no error |
| `gg→tt̄g` 6, 12, 15 | segmentation fault | completes |
| `gg→tt̄g` 1, 5; `gQ→tt̄Q` 1, 4; `QQ̄→tt̄g` 3 | completes | the same result |

A counter in `draw_schannel_order`, without the change to `find_iproc_map`, found another Born active at the first draw of each of these ten jobs and at none of the next 1,023. At fixed order (five of the channels) it found none: there `find_iproc_map` is called only with PineAPPL, and the other loops over all configurations select the previous sector again.

pp→e⁺e⁻jj, grouped, twelve channels of three directories: the other Born had a tree in each of them, so `sChan_order` reported no error. The first draws still took the order of another Born: with the same seed, four set-up jobs gave another result (`gg→e⁺e⁻QQ̄` 1, `QQ̄→e⁺e⁻gg` 1 and 14, `QQ̄→QQ̄e⁺e⁻` 9) and eight the same one. All complete with both versions.

With the final code the events are byte-identical to those of `9c4b2f3f13` for pp→W⁺W⁻hh (16 lanes, seed 42), pp→e⁺e⁻ and pp→tt̄ (16 lanes and 1 lane). Those of pp→tt̄j, 16 lanes, 10,000 events, are byte-identical to the ones before the whole change: 4.052e+02 ± 7.7 and 3.859e+02 ± 4.5 pb (seeds 42 and 43), mean 390.8 ± 3.9, against 395.0 ± 1.8 for three runs of the grouped Fortran output.

For such comparisons compile MC@NLO last: `gensym` writes `channels.txt` for the mode of the compilation, and `launch -x` takes it as it is. After a fixed-order compilation an MC@NLO run gets channels split into initial- and final-state FKS sectors, which `symmetry_fks_v3.f` excludes for event generation.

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

- `sborn` and the colour links of `sborn_sf` read the cached Born directly, without a request or a result structure, and the loader tries its last entries first. A colour link does not rebuild the Born, its channel weights and its flows. See "The direct lookup, as implemented" in `nlo_born_simd_efficiency.md`. (It replaced a first version that kept the result of the last request.)
- `born_evaluate` checks a request against constants instead of filling a `BornMetadata`, which allocated memory at each request.

The first applies to mg7 outputs only. A Fortran provider counts its requests to learn its helicities, and its generated files stay as they were.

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
