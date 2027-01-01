# The polynomial updates of the loop numerator

Study of 2027-01-01. `UPDATE_WL` and its relatives multiply the open loop, a polynomial in the loop momentum, by the
next vertex. Question: what do they cost, are they in C++, are they in SIMD?

- **MadLoop**: Fortran (`polynomial.f`), one event at a time.
- **MadMatrix virtual** (PR #706): C++, one event per SIMD lane, one updater per ALOHA vertex without its zeros
  (`madmatrix/loop_aloha.py`: `<vertex>_UPDATE`, and `<vertex>_TERMINAL` for the last update with its trace). Its
  numerator is 9 to 13 times faster than MadLoop's with AVX2 (`nlo_madmatrix_virtual_phase3d.md`).

## Cost before the changes below

Standalone C++ virtual, NinjaRS, Xeon Silver 4214, `simd_512`, percent of the cycles of the virtual (jobs 12574780 and 12574796,
without the printing of the check program):

| | updates | terminal updates | vertices, trees | rest of the kernel | reduction, glue |
|---|---|---|---|---|---|
| `g g > t t~ g`, 1 helicity, 8 events per call | 2.3 | 1.5 | 0.3 | 6.6 | 89.3 |
| the same, 1 event per call | 9.6 | 6.1 | 1.8 | 19.1 | 63.3 |
| the same, helicity sum, 8 events | 26.1 | 17.5 | 4.0 | 19.3 | 32.8 |
| `d d~ > e+ e- g`, 1 helicity, 8 events | 5.1 | 3.5 | 1.4 | 3.9 | 85.9 |
| the same, helicity sum, 8 events | 21.5 | 13.7 | 8.0 | 11.2 | 45.2 |
| `u u~ > t t~`, helicity sum, 8 events | 5.4 | 3.4 | 4.0 | 4.2 | 82.8 |

Whole MC@NLO runs (the `latest` and `ttjj` MadFlame profiles; Ninja, before the full pages of virtuals), percent of the run, updates and
terminal updates together: `t t~ j` 1.5 (C++) and 2.1 (Fortran, main), `t t~ j j` 2.2 and 1.7, `e+ e- j` 0.2 and 0.5.

## Done: shared products, and only the used memory cleared

1. **Shared products** (`madmatrix/loop_aloha.py`, `shared_sums`). The generator evaluates the coefficients of each vertex at a few random
   points and finds those that are the same up to 1, -1, i, -i (or twice that). Products and partial sums that several sums of an updater have are
   then computed once. For a fermion line out, rank 0 comes from rank 1: the numerator of the propagator is q-slash + P-slash + M. The updaters take the
   momentum and the mass of the line out for that. An updater keeps the plain form when sharing saves less than 10 % of its operations: the update
   of the three-gluon vertex (208 operations to 196), and the four-gluon ones. In `FFV1L2_1_UPDATE` 48 complex products become 8 (192 operations to 96).
2. **Buffers of `KernelPage::run`**. The multiplier of the helicity goes into the Born amplitudes, in which the loop coefficients are linear, so
   every pass adds to one buffer. Only the coefficients that a loop can have are cleared and copied to the lanes (`group_coefficients`, `group_sqso`).
3. **Scratch arrays**. `cxtype_sv x[N]` is zeroed at its definition; `loop::Scratch<N>` is not. The routines write these arrays in full.

The rank 0 of the three-gluon vertex (64 of its 208 operations) could be split too, for about 10 %: not done.

### The updaters alone

Xeon Silver 4214, time before over time after, ranks 1 to 3 (`vertices.cc`, job 12576542):

| | update, AVX-512 | terminal, AVX-512 | update, AVX2 | terminal, AVX2 |
|---|---|---|---|---|
| fermion to fermion (`FFV1L2_1`, `FFV1L1_2`) | 1.9-2.1 | 2.0-2.7 | 1.6-1.8 | 1.9-2.8 |
| gluon to fermion (`FFV1L3_1`, `FFV1L3_2`) | 2.9-3.1 | 2.1-2.8 | 2.4-2.7 | 2.3-3.1 |
| fermion to gluon (`FFV1L1P0_3`, `FFV1L2P0_3`) | 1.4-1.5 | 1.6-2.2 | 1.3-1.5 | 2.1-2.7 |
| three gluons (`VVV1L2P0_1`) | 1.0 | 1.4-1.5 | 1.0 | 1.4-1.5 |
| four gluons (`VVVV1L2P0_1`) | 1.0 | 1.4-1.6 | 1.0 | 1.5-1.6 |

The higher terminal factors are for a massless line, whose mass terms are skipped.

### The whole virtual

Standalone C++ virtual with NinjaRS, same node, one core per process (job 12576562, median of 3 rounds), microseconds per event:

| | events per call | kernel before | after | | total before | after | |
|---|---|---|---|---|---|---|---|
| `g g > t t~ g`, helicity sum | 1 | 140810 | 63613 | x2.2 | 148210 | 70380 | x2.1 |
| | 8 | 17564 | 7948 | x2.2 | 25043 | 15188 | x1.65 |
| `g g > t t~ g`, 1 helicity | 1 | 4995 | 2224 | x2.25 | 13522 | 9760 | x1.4 |
| | 8 | 623 | 282 | x2.2 | 8420 | 7591 | x1.1 |
| `g g > t t~ g`, helicity sum, AVX2 | 8 | 15623 | 7148 | x2.2 | 21484 | 13005 | x1.65 |
| `d d~ > e+ e- g`, helicity sum | 8 | 214 | 111 | x1.9 | 388 | 282 | x1.4 |
| `d d~ > e+ e- g`, 1 helicity | 8 | 29.9 | 16.2 | x1.85 | 201 | 184 | x1.1 |
| `u u~ > t t~`, helicity sum | 8 | 19.9 | 10.2 | x1.95 | 119 | 109 | x1.1 |

Points 1 and 2 give x1.6 to x1.9 on the kernel, point 3 another x1.15 to x1.2. MC@NLO runs were not timed: from the shares above, where the whole
numerator is 3 % of `t t~ j` and 5 % of `t t~ j j`, half of that is the most to expect.

### Checks

- Every updater against MadLoop's Fortran (`tests/input_files/loop_kernel_harness.py`, scalar and SIMD): 2.5e-15 at worst.
- `test_standalone_cpp_virtual` (C++ against MadLoop, grouped flavours, quadruple precision) passes with the change on top of
  `claude/standalone-loop-virtual-madmatrix`.
- 20000, 10000 and 1000 points of the three processes before and after: same Born and return codes, finite parts and poles the same to 1e-14 at the
  median and 8e-8 at the worst (unstable) point. The accuracy estimates differ, being rounding noise.
- Unit tests: `test_updater_sums` (real and complex mass), `test_group_coefficients`.

## What can still be gained

1. **Helicities in the empty lanes.** `KernelPage::run` gives an event one lane, so a helicity sum for one event leaves the others
   empty: 70 ms for `g g > t t~ g` against 15 ms per event in calls of 8.
2. **AVX2 rather than AVX-512 on the Xeon 4214**: the updaters that were not rewritten take up to 1.5 times less time per event, the others
   about 1.1 to 1.3 times less at rank 1 to 3.

## Reproducing

`loop_numerator_updaters/`: `prof.sbatch` and `poly_parts.py` (shares; its `d d~ > e+ e- g` runs need helicity 0 and at most 4 `perf` at a time), `runshare.py` (MC@NLO profiles),
`bench.cc` and `bench.sbatch`. Jobs on manneback in `/globalscratch/ucl/cp3/omatt/looppoly`. After the changes: `vertices.cc` and
`vertices.sbatch` (the updaters alone; `old.inc` and `new.inc` are the updaters of the two `LoopHelAmps_loop_sm.h`), `build.sbatch`, `time.sbatch` and `compare.py` (the whole virtual).
