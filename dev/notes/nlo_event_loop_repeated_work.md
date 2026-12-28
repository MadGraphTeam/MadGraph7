# NLO event loop: repeated and useless work removed

Dec 28, 2026 · MC@NLO event loop around the matrix elements, shared by `--me_exporter=mg7` and the Fortran output · baseline `daa421bbb6`

With the reals, the Borns and the virtual numerator in MadMatrix, the Fortran around them is about half of the CPU time of `t t~ j` and more than 60% of `e+ e- j`. This note covers work in that part that was done twice, or done for nothing.

## What changed

| | commit | change |
|---|---|---|
| 1 | `c2e045b48b` | reset only the scales and strings that an event uses |
| 2 | `6185ba62de` | S functions: one value per event, one numerator per call |
| 2b | `54ad379aa1` | S functions: `x*sqrt(x)` instead of `x**1.5d0` |
| 4a | `8cabbaae0d` | shower scales: cluster a Born once per draw |
| 4b | `24f1b55168` | R2 and UV couplings computed only for the virtual |

Item 3, a formula that replaced FastJet for two partons in the jet cuts (`28dff0f0ae`), was dropped in `18607891e1`: the cuts always use FastJet. See "Dropped" below.

### 1. Resets per event

- `write_event.f` set the whole `scalup_a(500,500)` to -1 for each event written. Now only the corner of the event's particles is set.
- `reweight_xsec_events.f` did the same for each event read. The readers in `handling_lhe_events.f` already reset the corner of the event when it has scales, and nobody reads the array when it has none.
- `handling_lhe_events.f` blanked 513 strings of 2000 characters after each event. Only FxFx (`ickkw=3`) writes them, so only FxFx blanks them.
- The same lines are on `main`. The commit touches only files that are identical there, so it can be cherry-picked.

### 2. S functions

`fks_Sij` is called with the same arguments for the MC subtraction and for the real emission, with the soft and collinear counterterms in between. It now keeps its last value for resolved event kinematics. The counterterm calls neither use nor replace it.

The value is not parked with the draws of a cohort. It is stored in `fks_Sij` together with everything it depends on: momenta, `(ii_fks,jj_fks,i_fks)`, xi, y, the partonic frame, the FKS pairs, the particle types and the masses. A draw resumed after another one can then only find its own value. In the default setup no draw is suspended between the two calls (`prepare_native_NLOPS_weights`), so one value is enough.

Inside the routine:

- The numerator is the same for every pair, up to the factor of the energy of parton i. It is computed at most twice per call instead of once per pair.
- The table of the pairs to skip was rebuilt at every call. A direct test replaces it: a pair listed in both orders counts once.

The square-root form of the power is a separate commit because it can change the last digit. Other values of `fks_a` and `fks_b` still use the general power.

### 4a. Shower scales of the Born

Every FKS sector of a draw asks for the shower scales of the same Born, and each request clustered it again. Each clustering table of `cluster.f` now keeps the scales of its last 32 Borns, with their key: momenta, channel, resonances of the channel and external masses. A change of an internal mass empties the store, even if a call that keeps no scales is the first to see it.

- **Why 32:** the draws of a cohort take turns, so one entry would be overwritten before its next use. The default cohort has 16 draws. A larger one only finds fewer values.
- **Contexts and flavour rows:** the tables are already separate for each native context and each flavour row, so sectors with another Born flavour cluster it on their own.
- **Damping:** the random damping is still drawn for every sector, so the random sequence is the same.
- **FxFx** is left out.

### 4b. Loop couplings

`update_as_param` runs at every change of scale. It also computed the R2 and UV couplings that depend on alpha_s: 85 of the 88 alpha_s-dependent couplings of `loop_sm`.

Readers checked:

- the reals, the Borns, the colour links and the extra counterterms use tree-level vertices only;
- the EW Sudakov code uses tree-level amplitudes;
- `BinothLHA.f` sets `updateloop` and updates the couplings itself before each virtual, for MadLoop and for the MadMatrix virtual alike;
- the multiple-precision couplings have their own update.

So an NLO output now computes them only when `updateloop` is set. That was already the rule for the loop parameters and couplings that do not depend on alpha_s. A coupling is skipped only if its name marks it as R2 or UV and no tree-level vertex uses it. The other outputs (MadLoop, loop-induced, reweighting) are unchanged.

### Dropped: two partons in the jet cuts (item 3)

`passcuts_jets` only asks for at least one jet. For two partons, FastJet's generalised-kT algorithms merge them if their distance is below the radius, whatever the power, so a direct test gives the same answer. It agreed with FastJet on all random points and saved 5.9% of the integration of `p p > e+ e- j` and 2.3% of `p p > t t~ j`. It was dropped by choice, not because of a wrong result: the cuts always run FastJet. `cuts.f` is the same as at the baseline.

## CPU before and after

Measured on Cascade Lake Xeons with AVX-512, `--me_exporter=mg7`, 16 draws per cohort, no folding. Each version is the executable of the same output with commits 1 to N applied. Eight pinned jobs ran at a time and each version ran 8 to 24 times, in rotated order. Instructions reproduce to better than 0.1%, CPU cycles to 0.3 to 1%, so the steps are given in instructions and the totals in both.

The first runs included item 3. The totals of `e+ e- j` and `t t~ j` were measured again without it, in jobs of three versions; the other processes never have two partons in the cuts, so theirs stand.

### Integration (MINT step 1, fixed number of points)

| process | CPU before | 1 | 2 | 2b sqrt | 4a | 4b | all, instructions | all, cycles |
|---|---|---|---|---|---|---|---|---|
| `e+ e- > j j` | 15.5 s | 0 | -0.9% | -1.1% | +0.2% | -0.3% | -2.1% | +0.5 ± 0.3% |
| `p p > e+ e-` | 12.4 s | 0 | -0.6% | -0.6% | -1.0% | -0.4% | -2.6% | -0.5 ± 0.4% |
| `p p > t t~` | 11.9 s | 0 | -3.1% | -1.7% | -1.7% | -3.0% | -9.6% | -8.4 ± 0.7% |
| `p p > e+ e- j` | 20.9 s | 0 | -2.3% | -1.8% | -1.8% | -1.6% | -7.4% | -7.5 ± 0.5% |
| `p p > t t~ j` | 8.1 s | 0 | -3.7% | -1.8% | -1.2% | -1.2% | -7.9% | -7.7 ± 0.5% |

- `e+ e- > j j` and `p p > e+ e-` do not get measurably faster here. The code layout alone moves the cycles by 1 to 2% between versions, as much as these steps.
- One call of `fks_Sij` takes 126 ns instead of 281 ns, and 25 ns when the value is found (laptop, five particles, with 2b).

### Event generation (MINT step 2) and `reweight_xsec_events`

| process | events | CPU before | after 1 | after all | item 1, instructions | all, instructions | all, cycles |
|---|---|---|---|---|---|---|---|
| `e+ e- > j j` | 8000 | 11.2 s | 8.3 s | 8.4 s | -29.7% | -30.0% | -27.0 ± 1.0% |
| `p p > e+ e-` | 6000 | 13.8 s | 11.4 s | 11.5 s | -21.6% | -22.5% | -19.2 ± 0.7% |
| `p p > t t~` | 2500 | 16.7 s | 15.2 s | 14.6 s | -7.6% | -11.8% | -13.7 ± 0.6% |
| `p p > e+ e- j` | 1000 | 27.0 s | | 24.8 s | -2.1% | -8.7% | -9.0 ± 0.5% |
| `p p > t t~ j` | 400 | 33.8 s | | 31.1 s | -0.7% | -8.1% | -8.6 ± 0.5% |

`reweight_xsec_events` changes only with item 1:

| process | CPU before | after | instructions |
|---|---|---|---|
| `e+ e- > j j` | 9.1 s | 6.4 s | -26.2% |
| `p p > e+ e-` | 7.3 s | 5.3 s | -24.8% |
| `p p > t t~` | 8.5 s | 7.2 s | -9.4% |
| `p p > e+ e- j` | 2.7 s | 2.3 s | -13.9% |
| `p p > t t~ j` | 1.8 s | 1.6 s | -8.5% |

### A complete run, profiled with MadFlame

This run still included item 3, which is now dropped. FastJet in the jet cuts was 2.1% of the run, so about 8% of the CPU time is saved without it (estimate, the complete run was not repeated).

`p p > t t~ j [QCD]`, 10000 events, `vector_size` 16, no folding, 12 cores: `daa421bbb6` and `385d2dd1b5` side by side
on the two sockets of one Cascade Lake node, then a second round with the sockets swapped. The number of matrix element
calls is the same up to one call in 1.34 million.

| | before | after | change | second round |
|---|---|---|---|---|
| wall time | 561 s | 502 s | -10.5% | -10.0% |
| CPU time, whole run | 5458 s | 4907 s | -10.1% | -10.0% |
| setting up grids | 2680 s | 2459 s | -8.3% | -8.2% |
| upper envelope | 2299 s | 2029 s | -11.7% | -11.9% |
| event generation | 476 s | 415 s | -12.8% | -11.0% |
| `madevent_mintMC`, cycles | 9.48e12 | 8.30e12 | -12.4% | -12.4% |

CPU times come from the context switches that perf records, not from the samples. The grids gain less because the
virtual takes a larger share there.

### Fortran exporter

Checked on `p p > e+ e- j` only.

- **Integration:** -4.7% instructions, -4.3 ± 0.6% cycles. Items 1, 2, 2b, 4a and 4b: 0, -1.5%, -1.1%, -1.1%, -1.0%.
- **Event generation:** -6.0% instructions, -6.3 ± 0.5% cycles. Item 1 gives -1.6% instructions.
- **`reweight_xsec_events`:** -14.2% instructions.

## Validation

The checks below were made with item 3 included. Without it, the integration grids and 4800 events (`p p > e+ e- j` with both exporters, `p p > t t~ j` with `--me_exporter=mg7`) are identical to those with it.

- **Events:** full MC@NLO runs (generation, grids, integration, events with scale weights, seed 42) give the same event file, byte for byte, before and after all commits except 2b. Ten outputs: `e+ e- > j j`, `p p > e+ e-`, `p p > t t~`, `p p > e+ e- j` and `p p > t t~ j`, each with `--me_exporter=mg7` (grouped) and with the Fortran exporter; 2000, 2000, 2000, 1000 and 500 events.
- **Each commit alone:** in the timing runs, the integrals and grids of commits 1 and 2 are identical to the baseline, and those of 3, 4a and 4b to those of 2b.
- **Fixed order:** the same runs before and after (all commits except 2b, seed 42) give identical integration grids and histogram files, for `p p > t t~` with both exporters, `p p > e+ e- j` with `--me_exporter=mg7` and `e+ e- > j j` with the Fortran exporter.
- **What 2b changes:** the last digits of the grids. With the same grids, none of 11900 events in four processes changes its particles, weight or scales. In 13 of them the reweighting record differs, in contributions that cancel to about 1e-17 or in the last printed digit.
- **S function:** old and new routine agree bit for bit on 60000 random calls that change every part of the key (before 2b).

New unit tests: `test_fks_sij_kept_value.py`, `test_nlo_loop_couplings.py`, and new cases in `test_fxfx_lhe_io.py` and `test_cluster_optimization.py`.

No IOTest golden drifts because of these commits. Two were already out of date at the baseline and fail in the same way there: `testIO_test_pptt_ewsudakovSA` and `testIO_test_ppzz_ewsudakov`.

## Limits

- FxFx keeps its own path: no stored scales, strings blanked per event.
- With two threads in one process, the kept S function would need one copy per thread, like the other saved variables of these routines. The event loop runs in one thread.
