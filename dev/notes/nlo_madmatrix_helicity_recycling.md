# Helicity recycling in the MadMatrix libraries of NLO outputs

Status (2026-12-27): built and validated on the branch of the draft NLO PR. Off by default: the two run-card
entries are `False` until the default is decided.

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
- `--nocompile` (`-x`) refuses a card whose entries are not those of the last build.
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
  the library uses its plain code and prints a WARNING ("WITHOUT the helicity..."). No run below printed it.
- A helicity row that is not in the tables is computed with the plain code.
- The probe scans many points at several energies, so nothing is dropped for vanishing at one point.

### Fallbacks to the plain code

| case | behaviour |
|---|---|
| several amplitude orders (QCD and EW mixed, SMEFT interference) | no recipe; plain, and the launch says so |
| parameters evolved by `running.py` | no recipe; plain, and the launch says so |
| particles of spin 3/2 or 2 | no recipe; plain |
| EW Sudakov amplitudes (`library_unit`) | plain: they are also compiled for derivatives |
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

TIMINGS_PENDING

## Not covered

- `SMEFTatNLO` was only generated: all its libraries of `u u~ > t t~` stay plain.
- GPU backends, and leading-order mg7 runs with a `me_frame` of final-state particles: the leading-order launch does
  not tell the probe about the frame, so the run-time check falls back to the plain code there (right, but slower).
