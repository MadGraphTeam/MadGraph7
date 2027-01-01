# The polynomial updates of the loop numerator

Study of 2027-01-01. `UPDATE_WL` and its relatives multiply the open loop, a polynomial in the loop momentum, by the
next vertex. Question: what do they cost, are they in C++, are they in SIMD?

- **MadLoop**: Fortran (`polynomial.f`), one event at a time.
- **MadMatrix virtual** (PR #706): C++, one event per SIMD lane, one updater per ALOHA vertex without its zeros
  (`madmatrix/loop_aloha.py`: `<vertex>_UPDATE`, and `<vertex>_TERMINAL` for the last update with its trace). Its
  numerator is 9 to 13 times faster than MadLoop's with AVX2 (`nlo_madmatrix_virtual_phase3d.md`).

## Cost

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

## What can still be gained

1. **Share the products.** In `FFV1L2_1` the 32 products of rank 1 per row are 8 products times 1, -1, i or -i, and rank 0 is the
   same 8 combined with the real loop momentum. The generated updater computes all 48. Written with the shared products
   (`bench.cc`), same numbers to 4e-16, ns per event:

   | rank before | `simd_512`, generated | shared | | AVX2, generated | shared | |
   |---|---|---|---|---|---|---|
   | 1 | 571 | 294 | x1.9 | 329 | 206 | x1.6 |
   | 2 | 1574 | 865 | x1.8 | 1059 | 723 | x1.5 |
   | 3 | 3548 | 1917 | x1.85 | 2351 | 1544 | x1.5 |

   Only this updater was tried. The other fermion vertices have the same structure; the gluon vertices and the terminal updates were not tried.
2. **AVX2 rather than AVX-512 on the Xeon 4214**: the same updater takes 1.5 times less time per event (table above).
3. **Helicities in the empty lanes.** `KernelPage::run` gives an event one lane, so a helicity sum for one event leaves the others
   empty: 128.5 ms for `g g > t t~ g` against 21.4 ms per event in calls of 8.
4. **The buffers of `KernelPage::run`.** It clears `m_lc` and `m_lc1` (272 groups of 70 coefficients, 2.4 MB each with 8 lanes) and adds one to
   the other, also for one helicity and for groups of lower rank. `run` by itself is 13 % of the virtual with one event and one helicity per call, more than the updates
   of any kind. With one pass it can write to `m_lc` directly, and only the used coefficients need clearing.

Nothing here is implemented.

## Reproducing

`loop_numerator_updaters/`: `prof.sbatch` and `poly_parts.py` (shares; its `d d~ > e+ e- g` runs need helicity 0 and at most 4 `perf` at a time), `runshare.py` (MC@NLO profiles),
`bench.cc` and `bench.sbatch`. Jobs on manneback in `/globalscratch/ucl/cp3/omatt/looppoly`.
