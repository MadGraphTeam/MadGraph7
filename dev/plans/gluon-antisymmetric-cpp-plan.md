# Four-gluon vertex as an anti-symmetric tensor, C++ output — plan

Status (2026-12-30): **steps 0, 1 and 2 are written**, with the removal of the
four-gluon diagrams off by default; see "What was done" below. **Step 3 (madspace)
is measured**, see its section. Steps 4 (GPU, only a first look, see step 3) and 5 (on by default) are not
started. The existing option (`set
merge_quartic_vertices`, see `gluon-quartic-plan.md`) is a different method and
stays as it is.

## What was done (steps 0 to 2)

Options of `output standalone` and `output mg7`:

- `--gluon_tensor=True|auto|False`, default `True` since 2027-01-01: remove the
  four-gluon diagrams. `auto` is from 5 gluons on. The Born of an NLO process
  always keeps them: its `|A_i|^2` are the channel weights of the integration,
  and it gains nothing (t t~ j j: real 61028 -> 40023 CPU s, Born 4063 -> 4040).
- `--gluon_routines=True|False`, default `True`: the hand-written three-gluon
  routines in the recycled code. The plain code keeps the
  ALOHA routines unless the diagrams are removed.

| where | what |
|---|---|
| `madmatrix/gluon_vertices.py` | which models qualify, the removal of the diagrams and its undoing, the slots of `X`, the calls |
| `backend/common/GluonKernels.h` | the routines |
| `hel_recycle.CppDialect` | one kinematics block per group of helicity copies |
| `OneProcessExporterMadMatrix` | the options, the refusals, the cut of the plain code |

Time per event, default build (`FPTYPE=v`, `simd_128`, Apple M5 Pro, one core),
gain over main:

| gluons | process | routines only | `--gluon_tensor=True` |
|---|---|---|---|
| 4 | `g g > 2g` | x1.10 | x1.08 |
| 4 | `g g > t t~ g` | x1.03 | x1.13 |
| 5 | `g g > 3g` | x1.32 | **x1.46** |
| 5 | `g g > t t~ 2g` | x1.07 | **x1.29** |
| 5 | `u u~ > 4g` | x1.06 | **x1.18** |
| 6 | `g g > 4g` | x1.14 | **x1.83** |
| 6 | `g g > t t~ 3g` | x1.01 | **x1.73** |
| 7 | `g g > 5g` | x1.03 (plain) | **x7.1** (recycled) |

At `g g > 5g` the block with the diagrams is over `HR_MAX_STMTS` with or without
the routines (331428 and 312804 statements) and the plain code is used; the one
without them is 76858.

`g g > t t~ 4g`, plain code for both, now cut into pieces (main did not compile in
64 minutes):

| | amplitudes | generation | compilation | memory | time per event |
|---|---|---|---|---|---|
| diagrams | 28215 | 237 s | 649 s | 2.6 GB | 67.1 ms |
| `--gluon_tensor=True` | 10395 | 230 s | 104 s | 2.2 GB | 32.7 ms (x2.05) |

(machine shared with other jobs, so the generation and compilation times are
upper values.)

Differences from the plan below:

- the four-gluon amplitudes are removed after the colour, not before: the basis
  and the matrix do not see it (`HelasMatrixElement.removed_diagrams`);
- a process that keeps only some of its diagrams is refused, by counting the
  four-gluon terms the cubic diagrams would make (`GluonTensor.missing_terms`);
- also refused: several amplitude orders (a squared-order constraint that leaves
  one is fine), and a four-gluon diagram that is an integration channel. The
  second happens when every diagram has a contact vertex, or with
  `max_t_for_channel` set low by an earlier `output madevent` of the session;
- the diagrams are removed in `generate_process_files`, not in the constructor,
  so that a Ctrl-C or an error always puts them back;
- the axial gauge of external gluons (`--axial_gauge`) is fine, only the gauge
  of the propagator matters.

**Precision.** |M|^2 differs from main by 1e-15 (median, double) but by 3e-9 at the
worst collinear point of 10000 at `g g > 3g`, and by 2e-6 for one helicity that is
6e-8 of the sum. This is not a loss of precision: the tensor takes the propagator
next to a four-gluon vertex from the other side of the diagram, and momenta that
balance to 1e-16 only give two values for it. On momenta that balance exactly the
two versions agree to the last digit in double-double, helicity by helicity, and
in double each is as close to it as the other.

Not done: no GPU was used (the GPU code compiles and agrees on the host emulator
of `.github/gpu_ci/host_hip`); the three "further ideas" of step 1 are not tried,
except `X` only where it is read, which is done.

`output madevent --me_exporter=...`, mentioned below, no longer exists: it crashed
for every C++ matrix element and madevent only uses the Fortran ones (decision of
2026-12-30). The option is refused for the leading-order outputs and stays for the
NLO ones.

## What is proposed

1. Remove the diagrams with a four-gluon vertex from the C++ matrix element and
   put their contribution back through the three-gluon vertices.
2. Compute the three-gluon vertex with hand-written C++ routines instead of
   the ALOHA ones.
3. Turn both on by default, for the C++ matrix elements only, from **5 gluons**
   on, a quark pair counting as one gluon. The Fortran output does not change.

### The method

A gluon current `J` made by a three-gluon vertex from `J_a` and `J_b` also
carries

    X^{mu nu} = J_a^mu J_b^nu - J_a^nu J_b^mu        (6 components, no propagator)

The next three-gluon vertex that reads `J` also reads `X`, with the four-gluon
coupling. This gives exactly the four-gluon contribution with the same colour
factor as that cubic diagram. So:

- only the diagrams without a four-gluon vertex are computed: (2n-5)!! of them
  for n legs, e.g. 945 amplitudes instead of 7245 for `g g > 5g`;
- the colour basis, colour matrix and JAMPs are the same as today;
- the result does not depend on how the diagrams are rooted: each four-gluon
  term belongs to one internal line of one cubic diagram.

The term uses the model's own four-gluon coupling. It does not assume that this
coupling is related to the square of the three-gluon one.

## Measurements behind the choices

Apple M5 Pro, one core, default C++ build (`FPTYPE=v`, SIMD, helicity
recycling), microseconds per event, gains relative to main. |M|^2 agrees with
main to 1e-15 (median, all double) for every column.

| gluons | process | main | first prototype | **hand-written ggg** | main + hand-written ggg |
|---|---|---|---|---|---|
| 4 | `g g > 2g` | 0.110 | x0.51 | x0.92 | x0.96 |
| 4 | `g g > t t~ g` | 0.858 | x0.91 | x1.05 | **x1.12** |
| 5 | `g g > 3g` | 1.970 | x0.82 | **x1.38** | x1.25 |
| 5 | `g g > t t~ 2g` | 12.4 | x1.10 | **x1.24** | x1.03 |
| 5 | `u u~ > 4g` | 10.5 | x0.82 | **x1.12** | x1.07 |
| 5 | `u u~ > t t~ 3g` | 50.1 | x0.95 | **x1.09** | not tried |
| 6 | `g g > 4g` | 35.6 | x1.25 | **x1.75** | x1.12 |
| 6 | `g g > t t~ 3g` | 233 | x1.39 | **x1.56** | x1.03 |
| 7 | `g g > 5g` | 2081 | x4.57 | **x4.85** | not possible |

- **The limit of 5 is right, but only with the hand-written routines.** Without
  them the method loses at three of the four processes with 5 gluons. At 4
  gluons it gains nothing over main with the same routines.
- At the limit, the gain is smaller when there are more quarks: x1.38 with
  gluons only, x1.09 with two quark pairs.
- `g g > 5g`: main is over the recycling size limit (`HR_MAX_STMTS`) and falls
  back to the plain code. With the limit lifted main takes 1561 us, so the
  method itself is worth about x3.6 there.
- The cost of producing the code (generation, compile time, memory, size) is in
  `gluon_quartic_speed.pdf`, Table 6. With 5 final-state particles generation is
  3 to 4 times faster. The code is 5 times smaller for `g g > 4g` and 2 times
  smaller for `g g > t t~ 3g`. For `g g > 5g` it is larger than main's, because
  main is not recycled there.

What made the difference in the routines, at `g g > 3g`:

| | us/event | gain |
|---|---|---|
| main | 1.970 | |
| first prototype | 2.410 | x0.82 |
| skip `X` where it is zero | 1.625 | x1.21 |
| and compute kinematics and propagator once per group of helicity copies | 1.426 | x1.38 |
| the same, forced inline | 2.028 | x0.97, and 3 times the compile time |

## Scope

On by default for the matrix elements written by
`OneProcessExporterMadMatrix`: `output standalone`, `output mg7`,
`output mg7_v5`, and the C++ side of `output madevent --me_exporter=...`.

Falls back to today's code, silently except for one line in the log, when:

| case | why |
|---|---|
| fewer than 5 gluons | no gain |
| the model's gluon vertices are not exactly the QCD ones | the identity needs them. `get_unrollable_quartic_vertices` checks the colour part only. Also needed: each colour term `f(1,2,e) f(3,4,e)` comes with its own Lorentz term `g14 g23 - g13 g24` and nothing else, the same coupling for the three terms, the three-gluon vertex is `VVV1`, and the four-gluon coupling order is twice the three-gluon one |
| FD and axial gauge | the gluon propagator is not `-g/p^2`. The method would still work; the routines would need that propagator |
| `merge_quartic_vertices` set by the user | an explicit choice wins |
| NLO real emission exporter | compared to the Fortran amplitude by amplitude, and split orders. Second round |
| loop matrix elements, Fortran, python output | not concerned |

Count used for the limit: external gluons plus half the number of external
quarks, of the production process (decay products do not count).

Option: `--gluon_tensor=auto|True|False` on the `output` line, `auto` by default.
An output option is possible here, unlike for `merge_quartic_vertices`, because
the change is made at export time and not while the diagrams are generated.

## Steps

Each step is one pull request, useful on its own, and can be stopped after.

### Step 0 — preparation (no change of results)

- **Fix the oversized wavefunction array.** `edit_processdata` reads
  `get_number_of_wavefunctions()` after `restore_original_numbering()` has put
  the slot numbers back, so `nwf` is the number of wavefunctions and not the
  number of slots: 111 instead of 51 for `g g > 4g`, 898 instead of 268 for
  `g g > 5g`. Read it before. This is the memory one GPU thread holds, so it
  matters most there, and it must be fixed first or the GPU comparison below is
  wrong.
- `export_cpp.py:853`: `self.amplitudes.index(amp)` is quadratic. A dictionary
  gives byte-identical output at `g g > 5g` and `g g > t t~ 3g`. At `g g > 6g`
  main is then generated in 24 minutes instead of more than 45.
- Cut the plain diagram code into functions of about 500 amplitudes when it is
  large. At `g g > t t~ 4g` main did not compile in 64 minutes as one function and
  takes 5 minutes in pieces. At n=5 the cut changes the gains below by less than 3%.
- Skip the probe build of the recycler when the size limit will refuse the
  result anyway (it does not finish at n=6).

### Step 1 — hand-written ggg routines, diagrams unchanged

New file `madgraph/iolibs/template_files/madmatrix/backend/common/GluonKernels.h`:

- `ggg_kin`: momentum sums, coupling and propagator. Once per pair of input
  lines, not once per helicity copy.
- `ggg_wf<XA,XB,XO>`, `ggg_n<XA,XB,XO>`, `ggg_amp<XA,XB,XC>`: current, current
  with a leg left off (P1N), and amplitude. The flags say which leg carries an
  `X`, so nothing is computed or added where it is zero. In this step all are
  false.
- `ggg_amp` closes on a leg without `X` when there is one.
- Not inlined on CPU. On GPU to be measured.
- Same denominator helper as ALOHA (`denom_sum2`), so the double-precision
  propagator and the mixed-precision behaviour do not change.

`hel_recycle.CppDialect` groups consecutive copies with the same input lines and
opens one `ggg_kin` for them. It has to be done there and not after the fact,
because `output mg7` rewrites the recycled code at launch from
`HelRecyclingRecipe.json`.

Used only for a vertex that is exactly the QCD one; the ALOHA routine otherwise.
Alone, this step gives x1.03 to x1.25.

Further ideas, to be tried here in this order and kept only if they pay:

1. *Kinematics once per set of legs.* The momentum and propagator of a line
   depend only on the external legs behind it: at most 56 sets at 7 legs,
   against 847 `ggg_kin` calls now at `g g > 5g`.
2. *One call per group.* Give the routine a table of slots and loop over the
   helicity copies inside, like `hr_p1n_fold` does. Smaller code, fewer
   calls; may bring n=6 under the recycling limit.
3. *`X` only where it is read.* A current that only feeds quark lines does not
   need it (`XO=false`).

### Step 2 — remove the four-gluon diagrams

- In `OneProcessExporterMadMatrix.__init__`, before the parent constructor:
  drop every amplitude that contains a four-gluon vertex, drop the
  wavefunctions no longer read, renumber. `restore_original_numbering` puts
  everything back at the end, so a second exporter on the same matrix element
  (`--me_exporter`) and later commands see the original.
- The diagram list keeps its length and numbering, with empty amplitude lists.
  Everything that reads diagrams (drawings, `subprocesses.json`, channels,
  crossing, MLM clustering) uses `base_amplitude` or the diagram index and does
  not move.
- Colour: `generate_color_amplitudes` must skip the removed amplitudes. The
  basis and the matrix are computed before the removal and do not change.
- `X` storage: a separate array `x_sv[nx][6]` with its own slots, and not
  `nw6 = 10` as in the prototype. `nw6` is in a header shared by all the P
  directories of an output, so the prototype's choice makes every quark-only
  process pay for it, in memory and in the loops that clear or copy `nw6`
  components.
- Recycler: propagate "carries X" from the producer of each slot; the P1N dot
  product runs over 4 or 10 components; a group never mixes the two (checked
  true for every process above).

### Step 3 — madspace

What can change is not only the speed of the matrix element. madspace takes its
channel weights from `|A_i|^2` of the cubic diagrams (`sde_strategy =
"diagrams"`, the default), and these now contain the four-gluon terms. The
integral is the same for any weights; the variance is not.

**Measured on 2026-12-30**, complete mg7 runs, option on against option off (off
already has the hand-written three-gluon routines). EPYC 7452 (manneback),
`simd_256`, 4 threads per run, the two versions of a seed at the same time on the
same node, 10000 events per run (5000 for `g g > t t~ 3g`, 50000 with MadNIS),
madspace built from source without SIMD. A factor above 1 is in favour of the
option; the errors come from the spread between seeds.

Default channel weights, `sde_strategy = "diagrams"`:

| process | seeds | RSD (lower is better) | unweighting efficiency | CPU per point | CPU per event | cross section |
|---|---|---|---|---|---|---|
| `g g > 3g` | 40 | 2.75 -> 2.78(1) | x1.01(2) | x1.07(3) | x1.07(4) | -1.1 sigma |
| `g g > t t~ 2g` | 60 | 2.33 -> 2.32(2) | x1.00(2) | x1.15(3) | x1.15(5) | 0.1 sigma |
| `g g > 4g` | 40 | 7.5 -> 7.4(2) | x1.00(6) | x1.66(4) | x1.72(10) | 0.3 sigma |
| `g g > t t~ 3g` | 24 | 4.86 -> 5.20(12) | x0.94(5) | x1.61(9) | x1.51(11) | 0.2 sigma |
| `p p > j j j j` | 12 | 28.0 -> 25.5(2.3) | x1.17(21) | x1.08(5) | x1.38(25) | -0.7 sigma |
| `g g > t t~ 2g`, MadNIS | 8 | 0.928 -> 0.930(9) | x0.99(4) | x1.07(8) | x1.05(9) | -0.3 sigma |
| `g g > t t~ 2g`, MLM | 10 | 2.55 -> 2.48(8) | x1.02(7) | x1.03(2) | x1.06(8) | -0.2 sigma |

With four gluons (Apple M5 Pro, 2027-01-01, 10 seeds of 20000 events per version): RSD
ratio 1.001(5) for `g g > t t~ g` and 0.999(4) for `g g > g g`, unweighting efficiency
x0.99(1) and x1.01(2), cross sections equal to 0.05 %.

`sde_strategy = "denominators"`: the weights do not see the matrix element, so
both versions give the same points and events, and only the speed moves.

| process | seeds | RSD, diagrams -> denominators | CPU per point | CPU per event |
|---|---|---|---|---|
| `g g > 3g` | 20 | 2.75 -> 2.26 | x1.09(4) | x1.09(4) |
| `g g > t t~ 2g` | 40 | 2.33 -> 1.76 | x1.16(3) | x1.16(3) |
| `g g > 4g` | 20 | 7.5 -> 5.9 | x1.62(6) | x1.63(19) |
| `g g > t t~ 3g` | 12 | 4.86 -> 3.71 | x1.62(10) | x1.60(29) |
| `p p > j j j j` | 6 | 28 -> 18.4 | x1.16(4) | x1.15(26) |

What this says:

- **The physics does not move.** All cross sections agree. The distributions of the
  unweighted events (p_T of the jets, eta, m_jj, smallest m_jj, s-hat, scale) agree
  too: p-values from 0.06 to 0.99 over all the histograms compared.
- **The gain per point reaches the event rate** for `g g > 3g`, `g g > t t~ 2g` and
  `g g > 4g`. The loss of efficiency suspected with the prototype is not there.
- **It is real for `g g > t t~ 3g`**: the weights spread more when they contain the
  four-gluon terms (RSD 6 % higher, 3 sigma), and a small part of the gain is lost.
- **The denominators are the better weights for all of these processes, with or
  without the option**, and cannot be spoilt by it. This is the way to turn the
  option on without the loss above (point 3 of the list below).
- **Low event numbers bias the rate, with either weight.** For `p p > j j j j` the
  denominators gave 8.44(3)e6 pb with 5000 events and the diagrams 8.55(1)e6 pb with
  10000. With 50000 events (3 seeds) they give 8.654(5)e6 and 8.671(4)e6 pb: the 1.3 %
  between them was the known low bias of mg7 at low statistics. The remaining 0.2 %
  (2.8 sigma) has the sign of the same bias (fewer points with the denominators) but
  that is not proven. The option on or off changes nothing.
- With several subprocesses (`p p > j j j j`) or with MLM the gain is small, because
  the four-quark processes or the clustering take most of the time.

Full processes at the multiplicities of the paper's throughput plot, gridpacks trained
for 100 iterations only, one core, time per point with the option off over on:

- both versions at the same time on two cores of one node, swapped at each pair (the
  second hardware thread of a core could belong to another job, hence the large errors):
  `p p > t t~ j j j` x1.46(10) (20 pairs), `p p > j j j j` x1.02(4) (14),
  `p p > e+ e- j j j` x1.00(8) (16);
- one after the other, on cores that other jobs could share (indicative): `p p > j j`
  x1.01, `j j j` x1.13, `t t~` and `t t~ j` x1.00, `t t~ j j` x1.04, `z z` with 0 to 2
  jets x1.00, `z z j j j` x1.04, `e+ e-` and `e+ e- j` x1.00.

Same comparison with the long training of the paper's plot (1e5 MadNIS iterations, 30 runs,
versions alternated on the same core, its second hardware thread idle):

| process | time per point, off over on | events/s, off -> on |
|---|---|---|
| `p p > j j j` | x1.092(7) | 4000(230) -> 4910(190) |
| `p p > j j j j` | x1.065(8) | 360(11) -> 411(18) |
| `p p > t t~ j j j` | x1.60(3) | 380(13) -> 556(21) |

One more multiplicity, trained only with the option on: `p p > 5j` gives 36.8(1.9) events/s
(30 runs; one of its 16 subprocesses trained with 30000 iterations only), half of the
paper's value for pyAmpliCol (73.8).

The errors are those of the mean over the runs. The two trainings are independent, so the
event rates also contain the difference between trainings. The absolute rate depends on
what else runs on the node: `p p > t t~ j j j` gives 424 -> 638 events/s at a load of
about 25 (of 128 threads) and 336 -> 474 at about 88, with the same gain per point.

The option matters where `g g > t t~ 3g` or many-gluon subprocesses dominate the cost;
elsewhere there are few gluons and the matrix element is not the main cost.

First launch (helicity filter and compilation on 8 threads) and size of the
compiled matrix elements:

| process | first launch, off -> on | libraries, off -> on |
|---|---|---|
| `g g > 3g` | 23 s -> 23 s | 0.37 -> 0.36 MB |
| `g g > t t~ 2g` | 36 s -> 31 s | 1.37 -> 1.10 MB |
| `g g > 4g` | 57 s -> 49 s | 2.90 -> 1.08 MB |
| `p p > j j j j` | 114 s -> 100 s | 4.64 -> 2.71 MB |
| `g g > t t~ 3g` | 358 s -> 206 s | 17.97 -> 10.37 MB |

First look on a GPU (H200, 3 seeds, madspace with CUDA, 1 host job of 8 cores). The
code compiles for CUDA and the cross sections agree with the CPU ones. Wall time per
point of the whole generation:

| process | GPU, off -> on | CPU (8 threads, `simd_512`), off -> on |
|---|---|---|
| `g g > 3g` | (off not recorded) -> 0.10 us | (off not recorded); 0.58 us with the option |
| `g g > 4g` | 1.11 -> 0.88 us (x1.26) | 3.52 -> 2.10 us (x1.67) |
| `g g > t t~ 3g` | 13.89 -> 11.10 us (x1.25) | 45.8 -> 23.7 us (x1.93) |

The gain is much smaller than on the CPU matrix element alone; where the rest of the
time goes on the GPU has not been looked at (step 4).

With madspace built with SIMD (`simd_256`, 10 seeds, diagrams) the CPU per point improves
by x1.05(5) for `g g > 3g`, x1.17(5) for `g g > t t~ 2g` and x1.76(12) for `g g > 4g`.

The list this answers:

1. Event rate, main against new, enough seeds to see 5% on the efficiency. Done.
2. The same with `sde_strategy = "denominators"`, which separates the effect of the
   weights from the speed. Done.
3. If the weights from `|A_i|^2` turn out to be worse, use the denominators for these
   processes. **To decide**, see above.
4. With MadNIS on, one process, and with MLM (the diagram drawn from `|A_i|^2`
   selects the clustering history). Done, no difference.
5. All cores against one thread. `g g > 4g`, 3 runs each, wall time per point: 53.7 ->
   29.5 us on 1 thread (x1.82), 3.24 -> 1.79 us on 32 threads of 16 cores (x1.81): the
   gain does not depend on the number of threads. `g g > t t~ 2g`: 16.0 -> 13.7 us and
   1.02 -> 0.875 us, x1.17 in both cases.
6. Launch: time to rebuild the recycled code and size of the library. Done.
7. Cross sections and distributions. Done.

### Step 4 — GPU

GPU builds use the plain code. There the prototype gives x2.5 at `g g > 5g` on
CPU without recycling, but no GPU was measured. To check on an NVIDIA and an AMD
card: speed at the best batch size, memory per thread (after step 0, slots times
components for `g g > 5g`: 268 x 4 for main, 94 x 10 for the prototype, less with
`X` stored apart), inline or not, compile time. If a GPU loses, `auto` means CPU
only.

### Step 5 — on by default

Switch `auto` on, add a line to `UpdateNotes.txt`, document the option in
`help output` and in `docs/`.

## Checks

| what | how |
|---|---|
| \|M\|^2 | new against main, all double: median below 1e-14 for every process of the table, plus `u u~ > u u~ 3g`, `g g > t t~ u u~ g`, `g g > h 3g` (heft: other vertices with gluons stay), `g g > t t~ 2g` with decays, and a non-QCD gluon vertex that must fall back |
| per helicity, per colour flow, per flavour | JAMPs equal, not only their sum |
| crossing and mirror | `p p > j j j j`, crossed against uncrossed |
| `--me_exporter` | the Fortran written next to it is byte-identical to today's |
| below the limit, and every fallback | output byte-identical to today's (after step 1: with the option off) |
| recycling | warm-up filter, `hr_check_stale`, `--hel_recycling=False` |
| MadSpin density, reweighting | one process each |
| precision | `precision_check` of mg7 on `g g > 4g`: no more unstable points than main |

New unit tests: the count of gluons, the test on the model's vertices, the number
of amplitudes left, the restored numbering, the grouping in the recycler. One
acceptance test: `g g > 3g` with the option on and off. They must be named in a
workflow or they never run. No reference file of the IOTests is expected to
change (they cover Fortran, python and ALOHA); if one does, stop and ask.

## Risks

- **Channel weights** (step 3) are the only place where physics performance, and
  not only speed, can change.
- **Diagram index in the events.** The diagram drawn per event, and so the
  resonances written and the MLM history, follows slightly different
  probabilities. Same status as today's gauge-dependent choice.
- **Tools that read one amplitude by number.** Amplitude numbers change inside
  the C++ code. `HelRecyclingFilter.json` and `cHrDropped` use them, but both
  come from the same export.
- **Models.** A wrong answer of the vertex test is a silent wrong result. The
  test must accept a short list of known forms and refuse everything else.

## Acceptance

Turn it on by default when, at 5 gluons and above, no process of the table is
slower than main by more than 2%, the event rate in mg7 is at least as good as
main's in all processes of step 3, and all checks pass.

## Where the prototype is

`quartic_speed/` (not committed): the PDF, `make_table.py`, and `prototype/` with
the scripts. `proto.py`, `proto_rec.py`, `vxkern.py`: the method. `ggg.py`: the
hand-written routines. `cxt.py`: validation and timing. `cost.sh`: generation and
compile cost. `mg7/`: the madspace runs.
