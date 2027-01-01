# Derivatives of the matrix element with dual numbers (madmatrix, `DUAL=1`)

One evaluation of a madmatrix library built with `DUAL=1` returns the matrix element and its
exact derivative along one direction in the inputs of the param_card (masses, widths,
couplings), at fixed momenta and fixed alpha_s. The first user is meant to be the EW Sudakov
of the NLO code (`--ewsudakov`), which needs derivatives of squared Born and Goldstone
amplitudes; nothing in the feature is specific to it.

User documentation: `docs/source/standalone.rst`. Tests:
`tests/unit_tests/iolibs/test_madmatrix_dual.py`.

    output standalone <dir> --derivatives=True
    cd <dir>/SubProcesses/P1_* && make lib DUAL=1 [BACKEND=...] [FPTYPE=d|f|m|v]

## Design

**A number type, exchanged in the whole library at build time.** A `Dual<T>`
(`src/Arithmetics/MadMatrixDual.h`) is a value and a tangent, `v + t eps` with `eps^2 = 0`. With
`-DMADMATRIX_DUAL` the typedefs `fptype`, `fptype_amp`, `fptype_colour`, `fptype_denom` and
`fpmodel` of `MadMatrixConfig.h` are Duals, so HELAS, the diagrams, the colour sum and the
model parameters are the same source as in the plain build. The alternative, templates on the
scalar type, would put both kinds of code in one library, but touches every generated
signature and the plain build with it. `DUAL` is independent of `FPTYPE` and `BACKEND`; it
adds `_dual` to the build directory and to the library names, so both libraries of an output
exist side by side.

**Momenta stay plain numbers** (`fptype_momenta`), since the derivative is taken at fixed
momenta. That is also where a momentum tangent would enter: make `fptype_momenta` a Dual, and
let `umami.cc` read the tangents. Nothing else assumes that momenta have none, except
`MadMatrixInvariants.h` (below) and the momentum loads of `MemoryAccessVectors.h`.

**The tangents start in the model parameters.** `Parameters` keeps one tangent per settable
parameter; `setIndependentParameters` and `setIndependentCouplings` run in Duals, so derived
masses, widths and couplings follow by the chain rule. This needs the model code to use
`fpmodel` instead of `double`, which is what `--derivatives=True` changes in the generated
files: `Parameters.{h,cc}` and a few declarations of `CPPProcess.{h,cc}`. The HELAS routines
(`HelAmps_*.h`) and the diagrams are the same. Without the option the generated code does not
contain it. alpha_s is an input of each event and has no tangent.

**One direction, not several.** In `get_par_ren_gmu` and `get_par_ren_alphamz`
(`Template/NLO/SubProcesses/ewsudakov_functions.f`) the shifts of the six inputs are constants
of the model times one logarithm of the phase-space point. The caller sets the direction once
per card and multiplies by the logarithm. The exception is `dmt_QCD`, proportional to another
logarithm (`ls_o_mt`), used for the LO2 term with `sud_mod == 2`: it needs a second direction,
hence a second instance or a second evaluation. (Phase 3f checked that the six shifts over the
logarithm do not depend on the energy, and that the directional derivative is the sum of the six
to 3e-8 on six processes; MadFKS runs do not use `sud_mod == 2`.) Several tangents at once would cost about one
extra plain evaluation each and widen every SIMD type.

**SIMD.** The arithmetic is done on `Dual<V>`, `cxDual<V>` with `V` a native vector: one vector
of values, one of tangents. In memory a `fptype_v` is `DualLanes<S,N>`, N Duals in a row, so
that `x[lane]` is a number of its own as in the plain build. Conversions are two shuffles.

**Comparisons look at the value.** A branch is taken as the plain build takes it. Three places
need more:

- the good-helicity scan keeps a helicity if its value *or* its tangent is not zero: a helicity
  that vanishes at the card can have a derivative (a zero Yukawa, say);
- `sqrt` and `pow` of a number without a tangent have none, also at 0, where the slope is
  infinite (wavefunctions of a momentum along the beam);
- the compensated invariant of `MadMatrixInvariants.h` corrects the value only. The tangent of
  `P^2 - M^2` is `-2 M dM` and has no cancellation.

**Two gcc lessons.** Both cost a factor of three to six before they were found, and neither
is visible with clang:

- gcc does not inline the operators by itself; every operand then goes through memory.
  `DUAL_INLINE` forces it. The compile time does not suffer (table below), unlike with
  double-double numbers, whose operators are ten times longer.
- gcc works element by element on a vector wider than the registers, and copies a struct of
  scalars scalar by scalar; the vector load that follows stalls on the narrow stores. So
  `DualLanes` stores two vectors of the register width, not an array of Duals and never one
  vector of twice the width.

A third one costs correctness: `DualLanes` is also read and written as `Dual<S>` (`operator[]`, and
the buffers of `fptype` viewed as vectors), which gcc takes for another object. It then drops the
lane writes of a vector that is copied whole afterwards. The class is `may_alias` for that reason, at
no cost in time; `test_vectors_written_lane_by_lane` fails without it.

## What works, what is refused

Derivatives per helicity (`UMAMI_IN_HELICITY_INDEX`) and per squared split order
(`UMAMI_OUT_SQUARED_ORDERS`), helicity filtering, C-parity dedup, flavour lanes, crossings,
`--axial_gauge`, the complex-mass scheme, `$` exclusions, all with `d`, `f`, `m`, `v`, scalar and
SIMD.

Helicity recycling is accepted at output time but a `DUAL=1` build does not use it: the warm-up
that decides which amplitudes vanish looks at values only. This is the main cost left (below).

Refused by make, with a message: `cuda`/`hip`, `FPTYPE=dd`, `DENSITY=1`, and an output written
without the option.

Refused at output, with a message: a process whose couplings use parameters that `running.py`
evolves. `RunningEvolution.h` evolves plain doubles, so the couplings would lose their dependence on
the card values of these parameters. An exporter that turns the option on by itself has to keep
another way for such a process (phase 3f: the Fortran derivatives).

Refused at run time, by the status the call returns:

- a tangent on the mass of an external particle that is massless at the card (its wavefunctions
  are other functions): `UMAMI_ERROR`, the only one that also prints a message, once;
- `UMAMI_IN_G_EW` (the dependence of the caller's coupling on the inputs is unknown):
  `UMAMI_ERROR_UNSUPPORTED_INPUT`;
- `UMAMI_IN_RANDOM_HELICITY` for an interference of split orders:
  `UMAMI_ERROR_UNSUPPORTED_OUTPUT`;
- a derivative asked for together with the outputs of an NLO Born (`NloBorn.h`: colour- and
  charge-linked Borns, split orders), which are returned as values only:
  `UMAMI_ERROR_UNSUPPORTED_OUTPUT`;
- a tangent on alpha_s, on a derived parameter or on one that the restriction card removed:
  `UMAMI_ERROR_UNKNOWN_PARAMETER`;
- `madmatrix_set_helicity_choice` (a choice made elsewhere did not look at tangents):
  `UMAMI_ERROR`.

## Interface

In `DUAL=1` libraries only, provisional (UMAMI 1.6 draft, see `umami.h`):

- `UMAMI_META_PARAMETER_DERIVATIVES`: 1, unsupported in any other library;
- `umami_set_parameter_derivative(handle, name, t)`: component of the direction, 0 at first,
  kept when a parameter changes; the good helicities are chosen again;
- `UMAMI_OUT_MATRIX_ELEMENT_DERIVATIVE` and `UMAMI_OUT_SQUARED_ORDERS_DERIVATIVE`: outputs of
  `umami_matrix_element`;
- `madmatrix_get_parameter_derivative(handle, name, &re, &im)`: of any parameter or coupling, a
  madmatrix extension.

(They replaced `madmatrix_set_parameter_derivative` and `madmatrix_matrix_element_derivative` with
phase 3f, which also adds `UMAMI_OUT_EW_SUDAKOV_DERIVATIVE`.)

Every helicity from one call: `UMAMI_IN_HELICITY_INDEX` is per event, so the caller passes the
same momenta once per helicity row, with the row in that input. The two outputs are then (helicity) and (squared order, helicity), averaged as the
matrix element is: the rows add up to it. Rows with a zero value and a zero derivative can be
left out. This costs as much as one helicity-summed call, against about four times that for one
call per row at a single phase-space point, and in SIMD the rows fill the lanes that a single
point leaves empty (Apple M5 Pro, `u u~ > z z`, one point, 18 rows: 5.0 us in `simd_128` `d` and
3.5 us in `v`; summed 8.0 and 8.4; one call per row 27).

The key numbers are to be agreed with the other authors of UMAMI. This differs from
the draft `UMAMI_OUT_EW_SUDAKOV_DERIVATIVES` of `origin/madspace-fks`, of shape (helicities, 6):
here the caller contracts the six inputs into one direction before the call. If the
`UMAMI_OUT_HELICITY_MATRIX_ELEMENTS` drafted for the NLO Born (another branch) is accepted, a
derivative of the same shape is its natural companion; it would save the copies of the momenta,
not time in the amplitudes.

## Validation

Reference: 8th-order central differences of the same process built with `FPTYPE=dd`. Largest
deviation over 16 points, for the inputs G_F, M_Z, M_W, m_t (with its Yukawa), M_H and the
tadpole switch one by one and for the combined EW Sudakov direction, on `scalar` and `simd_128`;
model `loop_qcd_qed_sm_Gmu_forSudakov` (its tree part):

| | d | m | v |
|---|---|---|---|
| derivative in one input, over itself: `e+ e- > t t~`, `g g > t t~`, `u u~ > z z` | 3e-12 | 2e-6 | 2e-5 |
| the same, `u d~ > w+ z` | 3e-13 | 6e-7 | 5e-5 |
| any direction, over the matrix element, all four | 3e-13 | 1e-6 | 7e-5 |

The first row is set by `g g > t t~` at a point where its derivative in m_t is small.
`u d~ > w+ z` in `v`: the matrix element of the plain `v` build is itself 1.3e-5 away from
double-double. In the combined direction the inputs largely cancel (the derivative is 0.04 to
0.16 of |M|^2, that in M_W up to 10 times |M|^2), which costs its relative accuracy that factor.
An input the process does not depend on gives exactly 0. The derivatives of the helicities add
up to that of the sum.

Also checked, on scalar and SIMD: three squared orders (`b b~ > t t~`), four flavours in one
call (`q q~ > z g`), the complex-mass scheme (`e+ e- > w+ w-`), `--axial_gauge=True` and the
default gauge (`g g > t t~ g`), `e+ e- > t t~ h`, `w+ w- > t t~`, `e+ e- > mu+ mu- $ z`, twelve
crossings in one call, and a change of card and direction on a live instance. Worst deviation
relative to the largest derivative: 2e-12 in `d` (1.7e-11 with complex masses, limited by the
reference), 4e-7 in `m`, 6e-6 in `v` and `f`. For the `$` exclusion the reference is a double
precision central difference, since its `dd` build does not compile (end of this note). Five of
these (squared orders, flavours, complex masses, `--axial_gauge=True`, `w+ w- > t t~`) were
repeated with gcc 13 on Intel (`avx512y`, `simd_512`) and AMD (`simd_256`), with the same result.

Analytic: at fixed masses |M|^2 of `u u~ > z z` is a pure power 2 of G_F, and
`G_F d|M|^2/dG_F / |M|^2 - 2` is 2e-15 (`d`), 7e-7 (`v`). The unit test does the same with powers
0, 1, 2 for the three squared orders of `b b~ > t t~`.

Against the Fortran `numder_born.f`, with the fix of its Born derivatives (they are 0 in
released versions since PR #512; the fix is on another branch), at the reference point of that
fix: `u u~ > e+ e-`, 2 TeV, helicity (-1 1 -1 1), where the matrix elements agree to 2e-9: the derivatives in G_F, M_Z, M_W agree to 2e-9,
2e-9, 7e-9, the others are 0 in both.

## Cost

Time of one evaluation with `DUAL=1` over one of the plain library; gcc 13.3, one pinned core of
an exclusive node, manneback, Xeon Silver 4214 and EPYC 7452, December 2026. Columns:
`u u~ > z z`, `g g > t t~`, `g g > t t~ g`, `g g > t t~ g g`.

One helicity per event, as the EW Sudakov asks for:

| | `FPTYPE` | uuzz | ggtt | ggttg | ggttgg |
|---|---|---|---|---|---|
| Intel, `scalar` | `d` | 2.1 | 2.2 | 2.2 | 2.4 |
| Intel, `avx512y` | `d` | 1.9 | 2.0 | 2.4 | 2.6 |
| Intel, `avx512y` | `v` | 1.6 | 1.6 | 2.0 | 2.2 |
| Intel, `simd_512` | `d` | 1.9 | 1.9 | 2.3 | 2.4 |
| AMD, `scalar` | `d` | 2.3 | 2.1 | 2.2 | 2.6 |
| AMD, `simd_256` | `d` | 2.4 | 2.4 | 3.0 | 3.4 |
| AMD, `simd_256` | `v` | 2.0 | 2.0 | 2.6 | 3.1 |

Sum over helicities, over the plain library without and with helicity recycling (the default):

| | `FPTYPE` | uuzz | ggtt | ggttg | ggttgg |
|---|---|---|---|---|---|
| Intel, `scalar` | `d` | 2.4 / 5.3 | 2.4 / 5.7 | 2.3 / 6.7 | 2.4 / 6.3 |
| Intel, `avx512y` | `d` | 2.6 / 6.3 | 2.6 / 5.7 | 2.8 / 7.5 | 2.9 / 6.0 |
| Intel, `avx512y` | `v` | 2.0 / 5.7 | 2.1 / 4.9 | 2.4 / 6.3 | 2.6 / 5.6 |
| Intel, `simd_512` | `d` | 2.7 / 6.6 | 2.5 / 5.6 | 2.8 / 8.2 | 2.8 / 6.3 |
| AMD, `scalar` | `d` | 2.7 / 5.9 | 2.3 / 6.1 | 2.5 / 7.1 | 2.7 / 7.0 |
| AMD, `simd_256` | `d` | 3.5 / 8.3 | 3.6 / 8.2 | 3.8 / 10.0 | 4.0 / 8.5 |
| AMD, `simd_256` | `v` | 3.4 / 7.8 | 3.3 / 7.0 | 3.7 / 9.6 | 3.9 / 8.7 |

`m` is within 10% of `d`. A dual evaluation gives the matrix element too, so the figures to
compare with are 3 (the matrix element and a central difference along the same direction) and 13
(with the 12 shifted evaluations of the Fortran). Per helicity the dual is cheaper than both,
except for `g g > t t~ g(g)` with AVX2, where it is on a par with 3. For a helicity sum against a
recycled library it is cheaper than 13 and dearer than 3: what is lost there is the recycling.
A finite difference must also change the parameters of the library between evaluations, and
keeps about 1e-8 of accuracy in double precision and next to none in `v`.

Compile time of a library, one job: 12 to 14 s plain, 14 to 19 s with `DUAL=1`, for processes
from `u u~ > z z` to `g g > t t~ g g`, and 12.5 against 14.8 s for `g g > g g h` in the heft model
(long vertices).

## Outputs without the option

The process-dependent files are byte-identical to those of the base commit (six processes). The
static headers and makefiles differ by `#ifdef MADMATRIX_DUAL` blocks, by type names that mean
the same there, and by loops over the components of a number (one). The
machine code of the plain libraries is the same with clang (scalar `d`; `simd_128` `m`, `v`)
up to the line numbers passed to `assert`. In `simd_128` `dd` two registers are also exchanged in
`SigmaKin.o`, without effect. With gcc the good-helicity scan, which runs once, gets
other registers, and the event loop is unchanged.

## Open questions

- Should `fpmodel` always be written, so that any output can be built with `DUAL=1` and the
  option disappears? The plain machine code would be the same. Every generated `Parameters.*` and
  `CPPProcess.*` would change, but no golden: the only one of MadMatrix is a `HelAmps_sm.h`.
- Helicity recycling: the warm-up would have to test tangents too, at the direction of the user
  or for every input. It is worth a factor of about two to three on a helicity sum, nothing on
  single helicities.
- `sud_mod == 2`: the second direction for `dmt_QCD`, by a second instance.
- The NLO real and Born exporters (`ProcessExporterMadMatrixNLOReal`, ...) do not pass the option
  yet.
- GPU: `MadMatrixDual.h` is written with `__host__ __device__`; the GPU backend needs its typedefs
  and memory accesses.
- Tangents of momenta: see above.
- AVX2 costs more than AVX512, probably for the lane conversions (four shuffles instead of two).
  Values and tangents kept as separate vectors in memory would remove them, at the price of
  `x[lane]` as a reference to one number.

Found on the way, not touched: `FPTYPE=dd` does not compile for a process with a `$` exclusion
(`theta_functionr` in `MadMatrixCxtypes.h`); a standalone output of the EW Sudakov loop model does
not compile either (`Parameters.cc` uses functions of the counterterms).
