# Helicity recycling in the MadMatrix libraries of NLO outputs

Status (2026-12-27): built and validated on the branch of the draft NLO PR. Off for now: the two run-card
entries are `False`, and both become `True` in phase 5 of the reactivation plan, with the other defaults (decision 25).

An NLO output of `--me_exporter=mg7` evaluates its real emission and everything at a Born point with MadMatrix
libraries (`SubProcesses/PMM_*`). Until now they were all plain code. They can now use the helicity recycling of the
leading-order outputs: a wavefunction that several helicities share is computed once, and an amplitude that vanishes
is not computed. The numbers do not change.

## Run card

| entry (hidden) | libraries | default |
|---|---|---|
| `hel_recycling_real` | real emission, `PMM_B<n>_R<m>` | `False` |
| `hel_recycling_born` | Borns `PMM_B<n>_B`, with colour links, spin correlations, helicities, flows and diagram weights; other counterterms `PMM_B<n>_C<m>` | `False` |

- The user can add the lines to the card, use `set`, or show the section with `update hel_recycling`.
- The entries are independent. A change goes through the compile step of the next launch.
- `--nocompile` (`-x`) refuses an entry that is off when the last build was recycled. For an entry that is on, plain
  libraries are right: a warning says that it has no effect.
- `output --hel_recycling=False` leaves the recycled code out of the output; the entries then only give a warning.

## Why it was plain before

Nothing was wrong in the kernels. The leading-order commands set `hel_recycling` in `do_output`, and the mg7 launch
measures the filter. An NLO output went through neither: it had no recipe, no split vertex routines (`P1N`) and no
launch pass. `NloBorn.cc` also called the plain `calculate_jamps` row by row.

## Design

- **One implementation.** Recipe, filter, probe, generated files and kernels are those of the leading order. The NLO
  part is `madmatrix/nlo_hel_recycling.py` (which directories, which entry), the call in the run interface
  (`update_hel_recycling` in `amcatnlo_run_interface.py`) and in the FKS standalone launcher.
- **Output.** Each directory keeps the plain code and gets a recipe (`HelRecyclingRecipe.json`).
- **Launch.** After `treatcards`, before anything is built, the filter is measured at `Source/param_card_compiled.dat`
  (the values that the run uses, with the widths that NLO sets to zero). The files of each directory are then written,
  recycled or plain. A directory whose files are already right is not touched, so it is not rebuilt.
- **No library tag.** A leading-order library carries its filter in its name, because one Python process can load
  several. An NLO executable is a new process each time, so one name is enough and the build stamp sees the new files.
- **Born.** `NloBorn.cc` needs the colour amplitudes of every helicity row. It now asks for all its rows at once
  (`calculate_jamps_of_rows`), recycled or not. All its outputs are computed from these amplitudes by the same code as
  before. The recipe covers all the good helicities, not only the C-parity representatives, because the
  spin-correlated term pairs rows that differ in one gluon.
- **Probe speed.** The directories of an output are measured in parallel, for the leading order too.

### What may be skipped, and in which frame

Most amplitudes that vanish do so because the beams are along z. A single diagram is not Lorentz invariant: a boost
along z keeps these zeros, a transverse boost does not.

- By default the Born is evaluated in the partonic centre of mass and the real in a frame boosted along z from it.
  The probe uses both kinds of points, so its zeros hold.
- With `me_frame` set to final-state particles, the matrix elements are evaluated in their rest frame, reached by a
  transverse boost. The probe then boosts half of its points transversely too, and the frame is part of the key of the
  filter: changing `me_frame` measures again. In g g > t t~ the 8 (helicity, amplitude) pairs that are skipped for
  beams along z are all computed in such a frame, and so are the 32 of g g > t t~ g.
- We follow the frame of the user. We do not move the real to another frame to keep the zeros: for polarised legs the
  frame defines the result.

### Checks at run time

- The good-helicity scan of the first events compares the skipped pairs with the parameters in use. If one is alive,
  the library uses its plain code and prints a WARNING ("WITHOUT recycling"), which the launch repeats if it
  finds it in the log of `test_ME` or `test_MC`. No run below printed it.
- A helicity row that is not in the tables is computed with the plain code.
- The probe scans many points at several energies, so nothing is dropped for vanishing at one point.

### Fallbacks to the plain code

| case | behaviour |
|---|---|
| several amplitude orders (QCD and EW mixed, SMEFT interference) | no recipe; plain, and the launch says so |
| parameters evolved by `running.py` | no recipe; plain, and the launch says so |
| particles of spin 3/2 or 2 | no recipe; plain |
| EW Sudakov amplitudes (`library_unit`) | plain: they are also compiled for derivatives. The Born of the same library is recycled; its probe is built without them |
| the probes stop with any error | plain at these parameters, with a warning |
| C++ virtual (`PMM_B<n>_V`) | not concerned |
| GPU reals | plain; the launch says so |
| polarised Born legs | the mg7 exporter refuses them already |
| FD gauge | NLO generation refuses it already |
| MadGraph7 not available from the output (`mg5_path`) | libraries stay as built, with a warning; switching off is refused |

## Validation (2026-12-27)

All local checks: Apple M5 Pro, `simd_128` unless said, double precision, `NLO_REAL_STRICT=1`.

### Pointwise, recycled against plain

256 random points in the centre of mass and 256 boosted along z. "Largest" is the largest difference over the points,
relative to the largest entry of that output at the point. Real: squared orders and diagram weights. Born: squared
orders, every helicity, colour flows, colour links, spin-correlated terms, diagram weights and all colour amplitudes.

| output | libraries compared | Borns, largest | reals, largest |
|---|---|---|---|
| `p p > t t~` (`scalar`) | 3 Borns, 3 reals | 4e-15 | 2e-15 |
| `g g > t t~ g` | 1, 6 (all) | 2e-14 | 1e-14 |
| `p p > t t~ j`, grouped | 2, 2 | 2e-14 | 1e-14 |
| `p p > w+ j` | 6, 7 | 0 | 1e-15 |
| `p p > w+ j`, grouped | 4, 4 | 0 | 1e-15 |
| `p p > e+ e- j`, grouped | 4, 4 | 0 | 2e-15 |
| `g u > e+ e- u g` | 1, 4 | 5e-15 | 4e-15 |
| `u u~ > e+ e-` [real=QED] | 1, 3 (all) | 0 | 0 |
| `u g > e+ e- u`, complex-mass scheme | 1, 3 | 0 | 3e-15 |
| `u u~ > a g` [real=QCD QED] | Born, extra counterterm, 1 recycled real | 0 | 0 |
| `u u~ > t t~`, QCD and QED orders mixed | 1, 5, all plain by the fallback | 0 | 0 |

Soft and collinear limits (depth 1e-1 to 1e-7) for g g > t t~ g, d g > t t~ d and u u~ > t t~ g: recycled and plain
have the same error against a double-double build. They differ from each other by up to 8e-9 at 1e-7 rad, where plain
SIMD and plain scalar differ by 2e-9: amplified rounding, no missing term.

### Against Fortran

- Reals: the stored Fortran values of `test_nlo_real_offload_contract.py` for grouped `p p > t t~` and `p p > w+ j`
  hold with recycled libraries (the first is now a permanent test).
- Borns: `check_fks` of an FKS standalone output, `--me_exporter=fortran` against recycled mg7, for g g > t t~,
  g g > t t~ g, g u > e+ e- u, g u > w+ d and g u > e+ e- u g. The Born and every colour link agree to 1e-15, the
  spin-correlated Born to 1e-14.

### Whole runs at a fixed seed (`p p > t t~ [QCD]`, `vector_size` 8)

| run | entries (real, born) | result |
|---|---|---|
| fixed order | 00, 10, 01, 11 | every channel within 5e-8; totals identical as printed; `test_ME` and poles 20/20 in all four |
| MC@NLO | 00 against 11, 10 against 01 | the same 1000 events each time (momenta to 3e-7 of the hardest energy); `test_ME`, `test_MC`, poles pass |
| fixed order, `me_frame = 3,4` | 00 against 11 | every channel within 6.4e-7 (plain scalar against plain SIMD: 2.5e-5) |
| `u u~ > t t~` mixed orders, fixed order | 00 against 11 | identical, plain by the fallback |

Switching the entries in one output rebuilds only the libraries concerned. `-x` with another setting stops with the
reason.

### With both entries off

`p p > t t~ [real=QCD]` was generated with this branch and with its parent `7aac36b977`. The libraries give the same
bits (5 libraries, `simd_128` and `scalar`, 512 points in the centre of mass and in a general frame, every output).
The generated files differ by the probe markers in `EvaluateDiagrams.inc`, the `P1N` routines and the recipes. The
output of `--me_exporter=fortran` differs only in `bin/internal`.

### Tests

- `tests/unit_tests/iolibs/test_nlo_hel_recycling.py` (launch pass, run-card entries, recycled libraries), in the CI
  step of `test_nlo_mg7_no_fortran_reals`.
- `test_grouped_qcd_ttx_madmatrix_simd_hel_recycling` (acceptance), next to the other Fortran comparisons.
- The leading-order recycling tests pass after the change of the shared code: `test_hel_recycle`,
  `test_madmatrix_hel_recycling_vs_plain`, `test_madmatrix_fd_hel_recycling_vs_plain`,
  `test_mg7_hel_recycling_param_scan`, `test_madmatrix_goodhel_per_flavor_choice`.
- No IOTest reference drifts because of this work. `testIO_FDgauge_madmatrix`, the FKS and the EW Sudakov ones already
  fail on the parent, with the same differences.

## Timings

Measured with the code of `df7b0c58b2`.

`--me_exporter=mg7`, `vector_size = 16`. Flavour grouping is on for `t t~ j` and `e+ e-`, and off for
`e+ e- j` and `w+ j` where a row does not say "grouped". (An earlier version of this section said on for all.) With
grouping off every library has one flavour.
The settings are written real/Born: 10 is real recycled, Born plain.

### Whole runs (Xeon Silver 4214, CascadeLake, 24 jobs on an exclusive node)

CPU summed over the channels and seeds. "ME" is the time of the reals and Borns: in fixed order the batch timer, which
covers both and not the virtual library; in MC@NLO the two sampled timers.

| run | plain CPU | ME share | virtual share | 10 | 01 | 11 | ME time, 11 | plain run repeated |
|---|---|---|---|---|---|---|---|---|
| `t t~ j` fixed order, AVX2, 2 seeds | 4682 s | 24.9 % | 49.6 % | -7.6 % | -3.1 % | -11.1 % | 1.91x less | -0.3 % |
| `t t~ j` MC@NLO, AVX2, 1 seed | 3783 s | 29.2 % | 20.5 % | -10.4 % | -1.2 % | -11.7 % | 1.78x less | not done |
| `e+ e- j` fixed order, AVX2, 3 seeds | 2866 s | 16.7 % | 2.7 % | -5.1 % | -0.5 % | -5.8 % | 1.64x less | 0.0 % (single seeds: up to 1.3 %) |
| `e+ e- j` MC@NLO, AVX2, 1 seed | 1516 s | 18.5 % | 1.5 % | -3.6 % | +0.3 % | -4.4 % | 1.44x less | not done |
| `e+ e- j` grouped, fixed order, AVX2, 2 seeds | 5274 s | 16.4 % | 1.9 % | -4.2 % | -1.0 % | -5.4 % | 1.54x less | -0.1 % |
| `e+ e- j` grouped, MC@NLO, AVX2, 1 seed | 897 s | 19.4 % | 1.2 % | -4.5 % | -0.7 % | -4.7 % | 1.38x less | not done |
| `e+ e- j` grouped, fixed order, `avx512y`, 2 seeds | 5241 s | 15.9 % | 1.9 % | -4.1 % | -1.1 % | -4.9 % | 1.54x less | -0.1 % |
| `e+ e- j` grouped, MC@NLO, `avx512y`, 1 seed | 891 s | 19.0 % | 1.2 % | -4.5 % | +0.1 % | -3.5 % | 1.42x less | not done |
| `e+ e- j` grouped, fixed order, `simd_512`, 2 seeds | 6306 s | 18.8 % | 2.7 % | -3.3 % | -1.1 % | -4.5 % | 1.33x less | -0.7 % |
| `e+ e- j` grouped, MC@NLO, `simd_512`, 1 seed | 1265 s | 22.4 % | 1.3 % | -4.7 % | -0.6 % | -4.2 % | 1.33x less | not done |
| `e+ e-` fixed order, AVX2, 2 seeds | 346 s | 8.7 % | 0.6 % | -0.1 % | +2.2 % | -0.7 % | 1.25x less | -2.0 % |
| `w+ j` fixed order, AVX2, 3 seeds | 814 s | 11.1 % | 2.2 % | -5.7 % | -0.8 % | -4.0 % | 1.58x less | +0.1 % (single seeds: up to 1.5 %) |
| `t t~ j` fixed order, `avx512y`, 1 seed | 1762 s | 21.9 % | 50.7 % | -6.1 % | -1.9 % | -8.9 % | 1.90x less | +0.3 % |
| `t t~ j` fixed order, `simd_512`, 1 seed | 2218 s | 25.4 % | 48.5 % | -7.7 % | -2.8 % | -10.8 % | 1.92x less | -0.2 % |
| `t t~ j` MC@NLO, `simd_512`, 1 seed | 4617 s | 30.4 % | 19.1 % | -11.1 % | -1.1 % | -11.9 % | 1.77x less | not done |
| `e+ e- j` fixed order, `simd_512`, 3 seeds | 3872 s | 20.2 % | 3.4 % | -7.3 % | -1.5 % | -8.5 % | 1.74x less | -0.3 % |
| `e+ e- j` MC@NLO, `simd_512`, 1 seed | 2116 s | 20.7 % | 1.6 % | -4.7 % | -0.3 % | -4.4 % | 1.37x less | not done |
| `w+ j` fixed order, `simd_512`, 3 seeds | 1066 s | 13.1 % | 2.6 % | -4.4 % | -0.2 % | -5.7 % | 1.63x less | -0.1 % (single seeds: up to 2.2 %) |
| `e+ e-` fixed order, `avx512y`, 2 seeds | 350 s | 8.3 % | 0.6 % | -0.9 % | +0.6 % | -2.9 % | 1.21x less | +2.3 % |
| `e+ e-` fixed order, `simd_512`, 2 seeds | 431 s | 10.1 % | 0.5 % | -2.3 % | -1.2 % | -3.7 % | 1.24x less | -2.3 % |

`avx512y`: AVX-512 instructions on 256-bit registers. `simd_512`: 512-bit registers, which `nlo_real_backend = auto` takes
on every machine with AVX-512. The one-seed rows of `t t~ j` have the seed 43, for which AVX2 gives -6.5 %, -3.0 %, -9.3 %
of 1792 s. For `w+ j` one run of 20 to 40 s scatters by 2 % and more: read its rows as "4 to 6 %", not 10 against 11.
The `e+ e-` runs last 10 to 25 s and scatter as much as recycling changes. In MC@NLO (20,000 events,
49 s of CPU with AVX2, 72 s with `simd_512`) recycling changes nothing that can be measured, in either direction.

The wall times of `e+ e- j` (40 to 165 s a run) scatter more than the effect. For `t t~ j` in fixed order (AVX2) the
wall time follows the CPU: -7.7 %, -2.9 %, -10.1 %.

On SkyLake (Xeon Silver 4116, 24 jobs on an exclusive node), both with grouping:

| run | plain CPU | ME share | virtual share | 10 | 01 | 11 | ME time, 11 | plain run repeated |
|---|---|---|---|---|---|---|---|---|
| `t t~ j` fixed order, `simd_512`, 2 seeds | 6492 s | 27.7 % | 47.9 % | -9.4 % | -3.2 % | -12.6 % | 1.93x less | +0.5 % |
| `e+ e- j j` fixed order, AVX2, 1 seed | 13429 s | 23.9 % | 32.0 % | -9.9 % | -0.1 % | -10.9 % | 2.01x less | +0.1 % |

### `simd_512` makes the whole run slower on this processor, with or without recycling

Plain code, CPU of the whole run:

| run | AVX2 | `avx512y` | `simd_512` | `simd_512` against AVX2 |
|---|---|---|---|---|
| `t t~ j` fixed order, seed 43 (AVX2 and `avx512y` on one node, `simd_512` on another of the same type) | 1792 s | 1762 s | 2218 s | +24 % |
| `e+ e- j` fixed order, 3 seeds (one node) | 2866 s | not done | 3872 s | +35 % |
| `e+ e- j` MC@NLO (one node) | 1516 s | not done | 2116 s | +40 % |
| `e+ e- j` grouped, fixed order, 2 seeds (one node) | 5274 s | 5241 s | 6306 s | +20 % |
| `e+ e- j` grouped, MC@NLO (one node) | 897 s | 891 s | 1265 s | +41 % |
| `w+ j` fixed order, 3 seeds (one node) | 814 s | not done | 1066 s | +31 % |
| `t t~ j` MC@NLO (two nodes of the same type) | 3783 s | not done | 4617 s | +22 % |
| `e+ e-` grouped, fixed order, 2 seeds (one node) | 346 s | 350 s | 431 s | +25 % |
| `e+ e-` grouped, MC@NLO (one node) | 49 s | 49 s | 72 s | +47 % |

Everything slows down, the Fortran included (phase space of `t t~ j`: 33 to 35 s with AVX2 and `avx512y`, 48 s with
`simd_512`), so it is not only the matrix elements. The likely cause is that this processor lowers its clock for 512-bit
instructions; the clock was not measured, but `dev/notes/nlo_mcatnlo_born_batches.md` saw a sign of it too (a higher
clock when fewer 512-bit instructions run). The processor also has a single AVX-512 multiply-add unit (Intel's data
sheet of the Silver 4214), so 512-bit registers bring no more arithmetic per cycle than 256-bit ones. This costs more
than recycling saves: `simd_512` with everything recycled (1978 s for `t t~ j`) is still slower than plain AVX2. The next
section has other processors.

### Whole runs on newer processors: `avx512y` is as good or better

Fixed order, seed 43, plain (00) and all recycled (11). The nodes are shared: each setting ran twice, and the runs alternate
between the widths. Turin: 24 jobs, with the node heavily loaded by others. Ice Lake: 12 jobs, node nearly empty. "Rest" is
the CPU outside the reals, the Borns and the virtual library. Mean of the two runs, in seconds:

| processor | process | setting | AVX2 | `avx512y` | `simd_512` | `simd_512` against `avx512y` |
|---|---|---|---|---|---|---|
| Ice Lake (Gold 6326) | `t t~ j` | 00 | 1220 | 1204 | 1260 | +5 % |
| | | 11 | 1117 | 1106 | 1193 | +8 % |
| | `e+ e- j` grouped | 00 | 905 | 905 | 974 | +8 % |
| | | 11 | 863 | 860 | 931 | +8 % |
| Turin (EPYC 9655) | `t t~ j` | 00 | 917 | 899 | 886 | -2 % |
| | | 11 | 899 | 854 | 912 | +7 % |
| | `e+ e- j` grouped | 00 | 724 | 697 | 692 | -1 % |
| | | 11 | 667 | 644 | 653 | +1 % |

The two runs of a setting agree to 0.4 % on Ice Lake. On Turin they differ by up to 6 %, and by 17 % in one case
(`t t~ j`, AVX2, 11): there only a difference near 10 % means something.

By part, `t t~ j` on Ice Lake: the plain reals and Borns gain from the wider registers (268 s with `avx512y`, 240 s with
`simd_512`), the virtual library loses more (619 s, 687 s), and the rest loses a little (317 s, 332 s). Once recycled, the
reals and Borns take the same time with both (157 s, 159 s), so nothing is left to pay for the slower virtual. In grouped
`e+ e- j` there everything is slower with `simd_512`: the reals and Borns (plain 154 s, 186 s; recycled 105 s, 139 s) and
the rest (732 s, 764 s). "Newer processors: the libraries alone" had promised faster reals and Borns. Why was not looked into.

### Cost of compiling (same jobs, wall time of the step that switches the setting, checks of the poles included)

| | recycled reals | plain reals | recycled Borns | plain Borns | library size, reals | library size, Borns |
|---|---|---|---|---|---|---|
| `t t~ j`, AVX2 (30 + 7 libraries) | 168 s (probes 53 s) | 87 s | 53 s (probes 17 s) | 50 s | 4.7 > 9.1 MB | 1.1 > 1.5 MB |
| `e+ e- j`, AVX2 (88 + 12) | 260 s (probes 130 s) | 107 s | 60 s (probes 22 s) | 36 s | 12.3 > 15.6 MB | 1.6 > 1.9 MB |
| `e+ e- j j`, AVX2 (47 + 11), SkyLake | 321 s (probes 94 s) | 166 s | 156 s (probes 35 s) | 87 s | 9.8 > 28.3 MB | 1.9 > 2.6 MB |
| `w+ j`, AVX2 (44 + 6) | 186 s (probes 64 s) | 108 s | 112 s (probes 57 s) | 41 s | 5.3 > 6.2 MB | 0.7 > 0.9 MB |
| `e+ e- j` grouped, AVX2 (24 + 6) | 104 s (probes 34 s) | 66 s | 61 s (probes 19 s) | 32 s | 3.8 > 5.1 MB | 0.9 > 1.0 MB |
| `e+ e- j` grouped, `avx512y` (24 + 6) | 100 s (probes 32 s) | 66 s | 50 s (probes 16 s) | 37 s | 3.8 > 5.2 MB | 0.9 > 1.0 MB |
| `e+ e- j` grouped, `simd_512` (24 + 6) | 132 s (probes 46 s) | 91 s | 71 s (probes 20 s) | 54 s | 4.3 > 6.0 MB | 1.0 > 1.2 MB |
| `e+ e-`, AVX2 (6 + 2) | 73 s (probes 25 s) | 64 s | 46 s (probes 13 s) | 36 s | 0.8 > 0.9 MB | 0.3 > 0.3 MB |
| `t t~ j`, `avx512y` (30 + 7) | 205 s (probes 65 s) | 110 s | 70 s (probes 21 s) | 45 s | 4.8 > 9.2 MB | 1.1 > 1.5 MB |
| `t t~ j`, `simd_512` (30 + 7) | 196 s (probes 61 s) | 115 s | 77 s (probes 23 s) | 51 s | 5.7 > 10.4 MB | 1.3 > 1.8 MB |
| `w+ j`, `simd_512` (44 + 6) | 183 s (probes 63 s) | 106 s | 58 s (probes 17 s) | 43 s | 6.0 > 7.6 MB | 0.8 > 1.0 MB |
| `e+ e- j`, `simd_512` (88 + 12) | 341 s (probes 209 s) | 126 s | 75 s (probes 28 s) | 99 s | 14.4 > 18.6 MB | 1.8 > 2.3 MB |

The plain Borns of `e+ e- j` on AVX-512 took longer than the recycled ones: steps this short scatter by tens of seconds.
When the filter of the same `param_card` is known, the probes take 0 to 3 s instead.

So with AVX2 the reals are paid back after about 17 minutes of running for `t t~ j` (81 s against 7.7 %), about 50
minutes for `e+ e- j` (153 s against 5.1 %) and about 23 minutes for `w+ j` (78 s against 5.7 %), whose runs here last
half a minute. The Borns of `t t~ j` cost 3 to 26 s more, near the scatter of this step. Those of `e+ e- j` and `w+ j`
do not pay on AVX2: 24 s and more against less than 1 %, which is within the scatter.

### Libraries alone (EPYC 7452, Rome, AVX2, one core, `t t~ j` and `e+ e- j`)

µs per event, plain > recycled, in batches of n events of all the flavours of the library.

| library | flavours | n = 1 | n = 8 | n = 16 | n = 64 | kB | compile s |
|---|---|---|---|---|---|---|---|
| `t t~ j` B1_B | 1 | 53.65 > 19.80 (2.71x) | 16.93 > 8.47 (2.00x) | 16.77 > 8.33 (2.01x) | 16.67 > 7.95 (2.10x) | 170 > 306 | 18 > 14 |
| `t t~ j` B2_B | 5 | 15.32 > 5.96 (2.57x) | 4.38 > 3.21 (1.37x) | 4.19 > 2.07 (2.02x) | 4.11 > 1.93 (2.13x) | 150 > 206 | 15 > 16 |
| `t t~ j` B1_R1 | 1 | 274 > 119 (2.30x) | 68.7 > 29.5 (2.33x) | 69.5 > 29.3 (2.37x) | 69.6 > 29.3 (2.38x) | 190 > 1131 | 13 > 32 |
| `t t~ j` B1_R4 | 5 | 53.6 > 20.8 (2.58x) | 13.16 > 11.69 (1.13x) | 13.02 > 5.86 (2.22x) | 12.94 > 5.48 (2.36x) | 161 > 323 | 13 > 18 |
| `t t~ j` B1_R3 | 5 | 46.8 > 18.8 (2.50x) | 11.55 > 10.74 (1.07x) | 11.48 > 5.38 (2.13x) | 11.38 > 5.02 (2.27x) | 161 > 322 | 12 > 16 |
| `t t~ j` B2_R2 | 45 | 12.83 > 5.70 (2.25x) | 5.00 > 4.00 (1.25x) | 4.88 > 3.85 (1.27x) | 4.79 > 2.66 (1.80x) | 145 > 191 | 12 > 14 |
| `t t~ j` B3_R2 | 45 | 12.78 > 5.47 (2.34x) | 5.64 > 3.83 (1.47x) | 5.55 > 3.67 (1.51x) | 5.43 > 2.53 (2.15x) | 145 > 195 | 13 > 15 |
| `e+ e- j` B10_B | 1 | 7.77 > 3.89 (1.99x) | 1.92 > 0.96 (2.00x) | 1.80 > 0.83 (2.17x) | 1.71 > 0.74 (2.31x) | 133 > 159 | 19 > 13 |
| `e+ e- j` B11_B | 1 | 5.96 > 3.58 (1.66x) | 1.47 > 0.87 (1.69x) | 1.36 > 0.74 (1.84x) | 1.30 > 0.65 (2.01x) | 137 > 159 | 15 > 12 |
| `e+ e- j` B11_R3 | 1 | 19.65 > 8.00 (2.46x) | 4.75 > 1.85 (2.57x) | 4.62 > 1.72 (2.69x) | 4.53 > 1.62 (2.80x) | 145 > 170 | 11 > 12 |
| `e+ e- j` B1_R1 | 1 | 29.48 > 10.51 (2.81x) | 7.18 > 2.48 (2.89x) | 7.06 > 2.34 (3.01x) | 6.99 > 2.26 (3.09x) | 132 > 216 | 11 > 14 |
| `e+ e- j` B8_R1 | 1 | 23.44 > 10.88 (2.15x) | 5.75 > 2.56 (2.25x) | 5.65 > 2.45 (2.31x) | 5.55 > 2.35 (2.36x) | 141 > 225 | 14 > 14 |
| `e+ e- j` B3_R7 | 1 | 9.68 > 5.44 (1.78x) | 2.26 > 1.18 (1.92x) | 2.16 > 1.09 (1.98x) | 2.07 > 1.00 (2.06x) | 140 > 158 | 11 > 12 |
| `e+ e- j` B9_R8 | 1 | 9.66 > 5.46 (1.77x) | 2.25 > 1.19 (1.90x) | 2.15 > 1.08 (1.99x) | 2.06 > 1.00 (2.06x) | 140 > 158 | 11 > 14 |

The scalar build gains 2.3x to 3.05x for `t t~ j`, and 1.5x to 2.7x for `e+ e- j`. A library with several flavours gains
least in small batches, because a recycled build takes SIMD pages of one flavour only. A whole run sees less than the
table for the same reason: a batch of reals holds 5.4 events on average for `t t~ j`
and 3.2 for `e+ e- j` (fixed order, AVX2).

### Libraries alone, AVX2 and AVX-512 (Xeon Silver 4214, CascadeLake, one core, `t t~ j`)

Each cell is µs per event, plain > recycled.

| library | flavours | n | simd_256 | avx512y | simd_512 |
|---|---|---|---|---|---|
| B1_B | 1 | 8 | 16.18 > 9.03 (1.79x) | 15.65 > 8.30 (1.89x) | 21.11 > 11.47 (1.84x) |
| B1_B | 1 | 16 | 15.99 > 8.87 (1.80x) | 15.47 > 8.13 (1.90x) | 20.90 > 11.27 (1.85x) |
| B1_B | 1 | 64 | 15.99 > 8.75 (1.83x) | 15.35 > 8.48 (1.81x) | 20.75 > 11.08 (1.87x) |
| B2_B | 5 | 8 | 4.43 > 3.28 (1.35x) | 4.28 > 3.18 (1.35x) | **5.52 > 6.46 (0.86x)** |
| B2_B | 5 | 16 | 4.30 > 2.14 (2.01x) | 4.14 > 2.08 (1.99x) | 5.30 > 4.00 (1.33x) |
| B2_B | 5 | 64 | 4.40 > 1.98 (2.22x) | 4.05 > 1.93 (2.10x) | 5.16 > 2.71 (1.90x) |
| B1_R1 | 1 | 8 | 63.30 > 30.89 (2.05x) | 58.77 > 28.27 (2.08x) | 73.25 > 31.70 (2.31x) |
| B1_R1 | 1 | 16 | 63.07 > 30.70 (2.05x) | 58.58 > 28.13 (2.08x) | 73.07 > 31.39 (2.33x) |
| B1_R1 | 1 | 64 | 63.00 > 30.84 (2.04x) | 58.69 > 28.20 (2.08x) | 73.24 > 31.64 (2.32x) |
| B1_R4 | 5 | 8 | 13.82 > 11.66 (1.18x) | 11.79 > 10.91 (1.08x) | **14.88 > 24.77 (0.60x)** |
| B1_R4 | 5 | 16 | 13.68 > 5.84 (2.34x) | 11.62 > 5.47 (2.13x) | 14.63 > 12.46 (1.17x) |
| B1_R4 | 5 | 64 | 13.56 > 5.77 (2.35x) | 11.53 > 5.10 (2.26x) | 14.51 > 6.19 (2.35x) |
| B1_R3 | 5 | 8 | 11.22 > 10.79 (1.04x) | 10.42 > 9.71 (1.07x) | **12.93 > 20.62 (0.63x)** |
| B1_R3 | 5 | 16 | 11.07 > 5.43 (2.04x) | 10.27 > 4.89 (2.10x) | 12.69 > 10.37 (1.22x) |
| B1_R3 | 5 | 64 | 11.00 > 5.05 (2.18x) | 10.17 > 4.53 (2.24x) | 12.54 > 5.19 (2.42x) |
| B2_R2 | 45 | 8 | 5.01 > 4.17 (1.20x) | 4.65 > 3.77 (1.23x) | **6.51 > 8.87 (0.73x)** |
| B2_R2 | 45 | 16 | 5.17 > 3.99 (1.30x) | 4.48 > 3.60 (1.24x) | **6.27 > 8.70 (0.72x)** |
| B2_R2 | 45 | 64 | 5.04 > 2.75 (1.83x) | 4.32 > 2.50 (1.73x) | 6.08 > 6.01 (1.01x) |
| B3_R2 | 45 | 8 | 5.59 > 4.03 (1.39x) | 5.16 > 3.79 (1.36x) | **6.50 > 8.88 (0.73x)** |
| B3_R2 | 45 | 16 | 5.43 > 3.85 (1.41x) | 5.01 > 3.62 (1.38x) | **6.29 > 8.69 (0.72x)** |
| B3_R2 | 45 | 64 | 5.30 > 2.65 (2.00x) | 4.85 > 2.49 (1.95x) | 6.08 > 6.04 (1.01x) |

**With `simd_512`, recycled libraries of several flavours are slower than the plain ones in small batches** (bold):
0.60x to 0.86x at n = 8, and still 0.72x at n = 16 for 45 flavours. A recycled build takes pages of one flavour, and a
page of eight lanes with one or two events costs as much as a full one. The reals of a whole `t t~ j` run come in
batches of 5.4 events on average. Libraries of one flavour gain 1.8x to 2.3x. With 256-bit registers nothing gets slower
(1.04x at worst).

**It does not happen in a real run of `t t~ j`.** In the whole runs the batch timer (reals and Borns, fixed order, seed
43) falls as much with `simd_512` as with 256-bit registers, in every process directory, those with quarks in the
initial state included:

| directory | `simd_512`, 00 > 11 | `avx512y`, 00 > 11 | AVX2, 00 > 11 |
|---|---|---|---|
| P0_gg_ttxg | 424.1 > 218.5 s (1.94x) | 291.4 > 152.9 s (1.91x) | 304.0 > 159.8 s (1.90x) |
| P0_gQ_ttxQ | 40.2 > 22.1 s (1.82x) | 27.7 > 14.8 s (1.87x) | 28.7 > 15.3 s (1.88x) |
| P0_Qg_ttxQ | 37.5 > 20.8 s (1.80x) | 26.2 > 14.1 s (1.86x) | 27.2 > 14.8 s (1.83x) |
| P0_Qxg_ttxQx | 20.2 > 10.9 s (1.85x) | 13.5 > 7.1 s (1.90x) | 13.8 > 7.4 s (1.86x) |
| P0_gQx_ttxQx | 17.5 > 9.4 s (1.85x) | 11.2 > 6.3 s (1.78x) | 11.7 > 6.1 s (1.92x) |
| P0_QQx_ttxg | 12.1 > 6.5 s (1.86x) | 7.5 > 4.1 s (1.82x) | 8.0 > 4.3 s (1.87x) |
| P0_QxQ_ttxg | 12.0 > 6.1 s (1.98x) | 6.9 > 3.9 s (1.78x) | 7.8 > 4.1 s (1.90x) |

"How many flavours a real batch holds" below says why.

**Grouped `e+ e- j` gains less with `simd_512`, but still gains in every directory** (fixed order, seeds 43 and 44, batch
timer, 00 > 11):

| directory | `simd_512` | `avx512y` | AVX2 |
|---|---|---|---|
| P0_Qg_Qemep | 618.4 > 445.8 s (1.39x) | 439.8 > 272.5 s (1.61x) | 454.1 > 280.7 s (1.62x) |
| P0_gQx_Qxemep | 174.0 > 131.1 s (1.33x) | 124.6 > 82.0 s (1.52x) | 129.2 > 84.5 s (1.53x) |
| P0_QxQ_emepg | 131.2 > 102.0 s (1.29x) | 85.3 > 60.5 s (1.41x) | 88.4 > 61.7 s (1.43x) |
| P0_gQ_Qemep | 125.3 > 101.4 s (1.24x) | 89.8 > 62.0 s (1.45x) | 93.2 > 64.1 s (1.45x) |
| P0_Qxg_Qxemep | 73.4 > 59.6 s (1.23x) | 52.4 > 35.5 s (1.48x) | 54.3 > 37.2 s (1.46x) |
| P0_QQx_emepg | 65.6 > 51.8 s (1.27x) | 43.8 > 31.3 s (1.40x) | 45.5 > 32.1 s (1.42x) |

Its libraries, all of several flavours; time of the plain code over that of the recycled code:

| libraries | flavours | n | simd_256 | avx512y | simd_512 |
|---|---|---|---|---|---|
| 2 Borns | 5 | 8 | 0.99x to 1.08x | 1.03x to 1.06x | **0.64x to 0.65x** |
| | | 16 | 1.60x to 1.74x | 1.65x to 1.68x | 1.06x to 1.07x |
| 3 reals of two quarks | 5 | 8 | 1.02x to 1.29x | 1.12x to 1.22x | **0.58x to 0.64x** |
| | | 16 | 1.98x to 2.30x | 2.09x to 2.34x | 1.15x to 1.23x |
| 2 reals of four quarks | 45 | 8 | 1.01x to 1.09x | 1.02x to 1.04x | **0.60x to 0.61x** |
| | | 16 | 1.02x to 1.10x | 1.02x to 1.04x | **0.59x** |
| | | 64 | 1.42x to 1.55x | 1.44x to 1.46x | **0.82x** |

The plain code is also slower with `simd_512` than with `avx512y` on this processor, by 1.2x to 1.4x at n = 16.

`e+ e- j` and `w+ j` on the same processor: seven libraries each, all of one flavour. Gain of the recycled code, smallest
to largest:

| process | n | scalar | simd_256 | avx512y | simd_512 |
|---|---|---|---|---|---|
| `e+ e- j` | 8 | 1.62x to 2.85x | 1.48x to 2.42x | 1.53x to 2.58x | 1.56x to 2.46x |
| `e+ e- j` | 16 | 1.64x to 2.88x | 1.57x to 2.58x | 1.65x to 2.56x | 1.64x to 2.56x |
| `w+ j` | 8 | 1.52x to 2.84x | 1.48x to 2.53x | 1.47x to 2.49x | 1.46x to 2.40x |
| `w+ j` | 16 | 1.57x to 3.05x | 1.65x to 2.78x | 1.68x to 2.88x | 1.66x to 2.62x |

Recycled and plain code agree to 2e-15 there, and to 2e-14 for `t t~ j`.

On SkyLake (Silver 4116) the libraries of `t t~ j` give the same picture: 1.8x to 2.3x for one flavour, 0.60x to 0.86x with
`simd_512` for several flavours at n = 8. The libraries of `e+ e- j j` there, gain of the recycled code:

| libraries | flavours | n | simd_256 | avx512y | simd_512 |
|---|---|---|---|---|---|
| 2 Borns, 3 reals | 28 | 8 | 0.91x to 1.08x | 0.89x to 1.08x | **0.61x to 0.66x** |
| | | 16 | 0.91x to 1.07x | 0.91x to 1.08x | **0.61x to 0.66x** |
| | | 64 | 1.90x to 2.39x | 2.05x to 2.25x | 1.27x to 1.52x |
| 2 reals | 4 | 8 | 1.21x to 1.27x | 1.25x | **0.72x to 0.76x** |
| | | 16 | 2.07x to 2.16x | 2.15x to 2.16x | 1.42x to 1.51x |

In the whole run its reals and Borns take 2.01x less time (AVX2), so real batches hold few of the 28 flavours; they were not
counted.

### How many flavours a real batch holds

A recycled build already sorts a batch by flavour and gives each flavour its own pages (`FlavorPages.h`). What it costs is
the number of pages against a plain build, which mixes flavours in a page. Counted in fixed-order runs of outputs with
grouping on (`[real=QCD]`, five flavours in the proton, `vector_size = 16`; a counter in a scratch copy of `umami.cc`):

| process | libraries | events per batch | flavours per batch | pages, recycled / plain, 4 lanes | 8 lanes |
|---|---|---|---|---|---|
| `t t~ j` | all reals | 5.8 | 1.2 | 1.09 | 1.14 |
| | reals of four quarks (45 flavours) | 2.3 to 3.3 | 2 | 1.7 to 2.0 | 2.0 |
| | Borns | 20 | 1 | 1 | 1 |
| `w+ j` | all reals | 5.5 | 1.6 | 1.25 | 1.45 |
| | reals of four quarks (32 flavours) | 3.6 to 5.3 | 3 | 1.8 to 2.5 | 2.5 to 2.9 |
| | Borns | 17 | 1 | 1 | 1 |
| `e+ e-` | all reals | 7.5 | 2 | 1.25 | 1.52 |
| | Borns | 28 | 2 | 1.07 | 1.09 |
| `e+ e- j` | all reals | 7.8 | 3.0 | 1.62 | 2.21 |
| | reals of four quarks (45 flavours) | 7.0 to 8.8 | 6 | 2.3 to 2.8 | **4.1 to 5.2** |
| | Borns | 20 | 2 | 1.09 | 1.20 |

A recycled library loses when this ratio is larger than the time of a plain page over the time of a recycled one. From
the timings of `t t~ j` on CascadeLake (plain: n = 8; recycled: n = 1) that limit is 2.8 to 4.3 with `simd_512` and 2.3 to
3.5 with `avx512y` for the libraries of several flavours. The largest limits, 4.2 and 4.3, are those of the four-quark
libraries, because a recycled page skips what its flavour does not need. For the one-flavour libraries of `e+ e- j` and
`w+ j` it is 1.6 to 2.5.

- `t t~ j`: at most 2 pages for 1, so every library should gain with `simd_512` too. The libraries that lose in the
  table above needed 5 to 8 pages for 1.
- Grouped `e+ e- j`: the limit of its four-quark reals is 3.7 to 3.8 with `simd_512` and 2.9 with `avx512y`. They need
  4.1 to 5.2 and 2.3 to 2.8 pages for 1, so recycling makes them slower with `simd_512` (about 0.84x) and a little faster
  with `avx512y` (1.15x) or AVX2 (1.19x). The other libraries gain 1.5x to 1.9x and are 83 % of the plain time of the
  reals and Borns, so the sum still gains. Pages times page cost gives 1.55x for the sum with `simd_512` and 1.65x with
  AVX2; the whole runs give 1.33x and 1.54x. The loss of the four-quark reals may therefore be larger than 0.84x; no timer
  separates them in a run.
- `e+ e-`: with `simd_512` a plain page costs 1.7 (Borns) and 2.0 to 2.2 (reals) recycled ones, so the count gives a gain of
  about 1.3x; the whole runs give 1.24x. The library timing with all five flavours in a batch of 8 gives 0.54x to 0.60x.
- MC@NLO was not counted, but `t t~ j` gains there as at fixed order, and `e+ e-` does not lose. The Phase 0 traces of
  `nlo_flavour_grouping_validation.md` have 2.2 lanes per event at 8 lanes for grouped Drell-Yan and 1.1 for `t t~`.

A call of one event includes the fixed cost of a call, so these limits are a little too low for light libraries.

### Newer processors: the libraries alone

The libraries of grouped `t t~ j` and grouped `e+ e- j` on Ice Lake (Gold 6326), Genoa (EPYC 9354) and Turin (EPYC 9655),
one core on shared nodes (2026-12-27). Gain of the recycled code in batches of 16 events of all the flavours, smallest to
largest; on Genoa the libraries of ungrouped `e+ e- j` too:

| processor | flavours | simd_256 | avx512y | simd_512 |
|---|---|---|---|---|
| Ice Lake | 1 | 1.92x to 1.96x | 1.90x to 2.00x | 1.63x to 1.76x |
| | 5 | 1.73x to 2.28x | 1.68x to 2.30x | 1.02x to 1.32x |
| | 45 | 1.03x to 1.38x | 1.02x to 1.39x | **0.62x to 0.68x** |
| Genoa | 1 | 1.62x to 2.72x | 1.70x to 2.66x | 1.88x to 2.80x |
| | 5 | 1.72x to 2.26x | 1.67x to 2.33x | 1.15x to 1.52x |
| | 45 | 1.03x to 1.44x | 1.06x to 1.48x | **0.60x to 0.75x** |
| Turin | 1 | 2.02x to 2.12x | 2.01x to 2.29x | 1.71x to 1.96x |
| | 5 | 1.63x to 2.40x | 1.58x to 2.45x | 1.03x to 1.41x |
| | 45 | 1.10x to 1.31x | 1.12x to 1.36x | **0.69x to 0.73x** |

Recycling behaves as on CascadeLake. The SIMD width does not: the plain code of a full batch is faster with `simd_512` than
with `avx512y`, by 1.2x to 1.6x on Ice Lake, 1.3x to 1.7x on Turin and 0.9x to 1.2x on Genoa.

With the pages of a real run (table above) times the cost of a page, the reals and Borns of one fixed-order run would take,
in seconds, plain > recycled. The pages are those of the counting runs, which are much smaller than the timed ones: only
the ratios can be compared with "Whole runs on newer processors", not the seconds.

| process | processor | AVX2 | `avx512y` | `simd_512` | `avx512y` / `simd_512`, recycled | four-quark reals, `simd_512` |
|---|---|---|---|---|---|---|
| `t t~ j` | Ice Lake | 76.6 > 33.0 | 73.7 > 31.4 | 60.2 > 24.9 | 1.26 | 2.06x |
| | Genoa | 61.1 > 24.3 | 57.2 > 22.3 | 62.4 > 21.2 | 1.05 | 2.42x |
| | Turin | 53.5 > 21.8 | 50.6 > 19.3 | 39.2 > 15.0 | 1.29 | 2.12x |
| `e+ e- j` grouped | CascadeLake | 16.1 > 9.8 | 15.6 > 9.4 | 24.3 > 15.7 | 0.60 | 0.84x |
| | Ice Lake | 12.7 > 7.4 | 12.2 > 7.3 | 11.0 > 6.9 | 1.06 | 0.87x |
| | Genoa | 10.3 > 5.9 | 9.4 > 5.5 | 10.7 > 6.4 | 0.86 | 0.92x |
| | Turin | 9.1 > 5.2 | 8.3 > 4.8 | 7.4 > 4.4 | 1.10 | 0.91x |

The method flatters `simd_512` on the newer processors. For the ratio in the last column but one, the batch timer of the
whole runs gives 0.99 instead of 1.26 for `t t~ j` on Ice Lake, 1.03 instead of 1.29 for `t t~ j` on Turin and 0.97
instead of 1.10 for grouped `e+ e- j` there, and 0.76 instead of 1.06 for grouped `e+ e- j` on Ice Lake. On CascadeLake
it was right (0.60 against 0.61). It also says nothing about the rest of a run (Fortran, virtual). "Whole runs on newer
processors" above decides.

### Do the rates agree?

The totals agree within a small part of their error at the same seed: `t t~ j` 392.2 or 392.3(3.7) and 394.5 or
394.6(3.0) pb, `e+ e- j` 162.0(6), 161.5 or 161.7(6), 160.8 to 161.0(5) pb, `w+ j` 16070(58), 16040(51), 16150(69) pb.
No run-time fallback to the plain code, and all poles pass.

One total of `e+ e- j j` differs more: 43.15(60) pb with only the Borns recycled, 43.51 to 43.54(60) pb with the other three
settings. That run split three channels into two jobs each, the others did not. The split follows the time a channel took
(`split_jobs_fixed_order`), and other jobs mean other random numbers. The three channels agree within 1.3 standard
deviations. So the same seed does not guarantee the same points when the timing changes.

Single channels are not identical. Recycled reals move a third to a half of the `e+ e- j` channel results by more
than 1e-6, the first adaptive step by up to 3e-4 and the last step by up to 1.7e-2 where a run then takes another number
of points. It is rounding, checked in two ways:

- Reals of `p p > e+ e- j` near the soft and collinear limits (20 libraries, 3 limits, 6000 points each): recycled and
  plain differ by at most 4e-8, at angles of 1e-7 to a beam. Moving the momenta by one unit in the last place there
  changes the plain result by its own size or more (this also breaks the mass shell by a rounding unit). At the generic
  end of the scan (1e-1 to 1e-2) recycling changes at most 2e-13.
- Same process, one seed, fixed order: plain scalar against plain SIMD moves a channel by up to 6.1e-4 (median 1.4e-6 in
  the last step), recycled against plain SIMD by up to 5.8e-4 (median 1.0e-5).

### Defaults

Both entries are `False` for now. The user decided on 2026-12-27 that `hel_recycling_real` and `hel_recycling_born` both
become `True` in phase 5 of the reactivation plan (decision 25), where all the defaults change together. What the
measurements say on this choice:

- Reals: 3 to 11 % less CPU in every run with a jet, for 0.6 to 0.7 (grouped `e+ e- j`), 1.3 to 1.8 (`t t~ j`, `w+ j`), 2.6
  (`e+ e- j j`, and `e+ e- j` with AVX2) and 3.6 (`e+ e- j`, `simd_512`) more minutes of compilation.
- Borns: 1 to 3 % for `t t~ j`, about 1 % for grouped `e+ e- j` and for `e+ e- j` at fixed order with `simd_512`, nothing
  measurable elsewhere. The compilation costs at most some tens of seconds more.
- `e+ e-`: 1 to 4 % at fixed order, within the scatter of these short runs, and nothing in MC@NLO.
- No run on an exclusive node loses with `simd_512`. Grouped `t t~ j` saves as much as with 256-bit registers, and
  grouped `e+ e- j` nearly as much (-4.5 % against -5.4 % with AVX2 at fixed order), although its four-quark reals get
  slower. So the defaults of decision 25 need no exception for a backend or for a library.
- Keeping those four-quark reals plain with `simd_512` would save about 1 % of the run, 3 % at most (estimated from the
  pages). The number of flavours alone is no criterion: the 45-flavour libraries of `t t~ j` gain.
- Not about recycling: on CascadeLake (Silver 4214) `auto` takes the slowest SIMD choice, `simd_512`, which costs 20 to
  47 % more CPU for the whole run than AVX2. `avx512y` costs the same as AVX2 there (-2 to +1 %). For grouped `e+ e- j`
  with everything recycled, `avx512y` takes 4983 s and `simd_512` 6022 s. On Ice Lake and Turin the whole runs show no
  gain from `simd_512` once everything is recycled, and a loss of 8 % on Ice Lake (`t t~ j` and grouped `e+ e- j`). No
  whole run was done on Genoa; its libraries alone give 0.86x to 1.05x. This session proposed `avx512y` for NLO outputs.
  **The user decided on 2026-12-27 to keep `simd_512`:** `auto` does not change. Who wants the other width sets
  `nlo_real_backend = avx512y`.
- A short run of a light process loses time with either, because the compilation costs more than it saves. Such a user
  sets the entries to `False`.

## Not covered

- `SMEFTatNLO` was only generated: all its libraries of `u u~ > t t~` stay plain.
- GPU backends, and leading-order mg7 runs with a `me_frame` of final-state particles: the leading-order launch does
  not tell the probe about the frame, so the run-time check falls back to the plain code there (right, but slower).
