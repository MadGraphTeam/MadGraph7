# `output standalone` of a one-loop process: the C++ virtual

Plan of 2026-12-31, on `1a7e582757`. Stage 1 of `dev/notes/loop_reduction_simd_strategy.md`.

**Decided by the user on 2026-12-31: C++ by default**, the proposal of section 1. Also: NinjaRS stays optional in mg7 outputs (used when installed), so every timing names the library that ran.

**Done on 2026-12-31.** What differs from the plan below:

- The timers are switched on at run time (`umami:loop_timers`), not by a macro: without them no clock is read, and one build does both.
- The default point is the first RAMBO point, that of the tree-level `check_sa.exe`, not the one MadLoop's `check` prints. `check` prints its fourth point, and from the second one on every particle has `px = 0`: `RAMBO` in
  `check_sa.inc` keeps `IBEGIN` between calls but not `TWOPI`, so the azimuth is lost (gfortran 16.2; undefined, so another compiler may differ). To compare, give both programs the same momenta (`PS.input`).
- The return code of the first events has tens digit 3 or 4 (set-up of the filters), and MadLoop returns 130 there without a stability test.

Results against MadLoop (Mac, Ninja, COLLIER, CutTools; 200 RAMBO points at 1 TeV for each of `u u~ > t t~`, `d d~ > e+ e- g`, `g g > t t~ g`):

- Born within 2e-12, finite part and poles within 7e-12, same return codes except on MadLoop's four set-up points.
- `g g > t t~ g` with `MLStabThres` 1e-9 on the 34 least accurate of 12000 points: within 2e-10, 12 points in quadruple precision in both. One point within a factor 10 of the threshold is rescued in the C++ only.
- 36 soft or collinear points of `g g > t t~ g` (gluon energy or angle down to 1e-7) at the default threshold: same codes, 6 rescued and 8 unstable in both. Three stable points differ by 1.6 to 3.3 times MadLoop's accuracy (at 1e-8 to 1e-6).
- The answers do not depend on the number of events per call (1, 2, 3, 8, 1024: same bytes, from the same filter files).
- The double pole of `g g > t t~ g` is off from -9 by 6e-8 in both codes: the top width of the card. With width 0 it is -9.00000000000002.
- An NLO output (`p p > e+ e- j [QCD]`) is the same file by file before and after the split, except the templates changed on purpose (with a fixed `PYTHONHASHSEED`: `HelAmps` orders its lines by hash).

- On Linux (gcc 13.3, `simd_512`) with NinjaRS installed, the unit tests and `test_standalone_cpp_virtual` pass; Ninja and NinjaRS agree within their accuracy on 200 points of each process.

`CTModeRun` 0 and 4 to 6 (quadruple precision only) are refused by the C++ virtual, as before. `MLStabThres` 0 sends every point to quadruple precision (and declares it unstable). `--threshold` does so only for points with an accuracy above 0:
NinjaRS finds exactly 0 for `d d~ > e+ e-`.

The timing is in section 8 of `dev/notes/loop_reduction_simd_strategy.md`.

## 1. What `output standalone` does for existing scripts

Today the MadLoop interface reads `output standalone` as `output standalone_fortran` (`CheckLoop.check_output`, `madgraph/interface/loop_interface.py`). A script that writes a loop process this way gets MadLoop's Fortran
directory. The task changes that, so such a script would find another directory: `check_sa.exe` and a C++ library in place of `make check`, `check_sa.f`, `PS.input`, `loop_matrix.f` and the f2py module.

Who uses it today: the example of `docs/source/tirust.md`, five tests of `tests/acceptance_tests/test_cmd_madloop.py` and users' scripts. Three of the five tests are loop-induced (`g g > z z`) and would stay Fortran under the rule below; the other two (`z > q q~ [virt=QED]`, `u u~ > z{0} z{0} [virt=QCD]`) read the Fortran files and would ask for `standalone_fortran`.

**Decided**, the rule of the NLO output (`docs/source/nlo_output.md`):

- `output standalone` writes the C++ virtual where MadMatrix can evaluate the process.
- Otherwise it writes Fortran, as today, with a warning that gives the reason: loop-induced processes (`[noborn=QCD]`, `[sqrvirt=QCD]`), Majorana fermions, colour sextets, spin 3/2 or 2, polarised beams, `--density`, `loop_optimized_output False`, an OLP.
- `output standalone_fortran`, `output` without a format, `standalone_rw` and `matchbox` do not change.
- A script that reads the Fortran files of a process with a Born needs `output standalone_fortran`. The documentation and a line of the log say it.

The alternative, not taken, was an option, `output standalone --me_exporter=mg7`, with the default as it is: no script changes, but `standalone` keeps two meanings (C++ for trees, Fortran for loops).

No other new option of `output`. The check program gets options of its own (section 4).

## 2. What the NLO output has already

| Piece | Where | In a standalone output |
|---|---|---|
| UMAMI library of the virtual: finite part and poles per squared order, accuracy, return code, Born | `LoopUmami.h`, `LoopUmami.cc` | as it is |
| Kernel, couplings, rescue library, export lists | `ProcessExporterMadMatrixNLOReal.generate_virtual_process` | the first half as it is; the second half (`nlo_virtual.inc`, `.mk`, `.f`) is the Fortran bridge, not needed |
| Loop routines, common directory `PMM_V`, reductions | `finalize_nlo_virtuals`, `_write_virtual_common` | as they are |
| Tree routines and model library | `finalize_nlo_model` | the model pass only |
| Build | `madmatrix.mk`, when it finds `LoopNumerator.h` | as it is, plus a rule for the check program |
| Which reductions | the `LINKLIBS` that the loop exporter writes in `makefile_loop` | the same choice, without writing MadLoop |
| `MadLoopParams.dat`, `MadLoop5_resources` | `write_madloop_resources` | as it is |
| Check program | none: the harness drives a MadLoop output | **new** |
| Timers in the virtual | none | **new**, off by default |

So most of the work is the exporter's order of calls, the check program and the tests.

## 3. The output

    my_ttxg/
      Cards/param_card.dat, MadLoopParams.dat
      src/, backend/, lib/
      SubProcesses/PMM_V/            the reductions and loop routines, shared
      SubProcesses/P1_gg_ttxg/       LoopNumerator.h, LoopCouplings.h, LoopUmami.cc, LoopRescue.cc,
                                     check_loop_sa.cc, makefile, MadLoop5_resources/

1. Split `generate_virtual_process` in the library (shared) and the Fortran bridge (NLO only). An NLO output must stay the same, file by file.
2. A standalone exporter for loops, which the MadLoop interface calls in place of the Fortran one. The checks that send a process to Fortran run before anything is written.
3. `make` in a P directory builds `PMM_V`, the library, its rescue and `check_sa.exe`.
4. `launch` recognises the directory as `standalone`; the MadLoop interface must then use the launcher of the C++ standalone, with `MadLoopParams.dat` among the cards.

## 4. The check program

It calls the library through UMAMI only, as another caller would.

- `matrix [energy]` (default): one RAMBO point, the one of MadLoop's `check`. It prints the momenta, the Born, the finite part and the poles per squared order, the accuracy and the return code.
- `perf`: time per event for 1, 2, 4, 8, ... events per call (`--events-per-call`), for one helicity and for the sum, median of several repetitions. The calls that set up the helicity and loop filters are not timed.
- `--momenta <file>` and `--dump <file>`: raw doubles, as the tree program.
- The parts (numerator, reduction, scalar integrals, glue): timers around the kernel and the calls of the reduction, behind a compile-time macro, so that the NLO library pays nothing. The scalar integrals are inside the reduction libraries:
  a timer there needs their sources, so this part comes from `perf` samples unless a library reports it.

## 5. Validation

- `u u~ > t t~`, `d d~ > e+ e- g`, `g g > t t~ g`: the C++ and the `standalone_fortran` output on the same momenta, per point, with the criteria of the harness (same return code away from the threshold; answers within max(1e-9, MadLoop's accuracy)).
- The rescue: the same with a low `MLStabThres`, which sends points to quadruple precision, and points close to a soft or collinear limit.
- Results do not depend on the number of events per call.
- Unit tests: what is written for a process with a Born, the processes that stay Fortran and their reason, `standalone_fortran` unchanged, the NLO output unchanged by the split, a small build with its check against MadLoop.
- Timing on manneback, with Ninja and with NinjaRS, added to `loop_reduction_simd_strategy.md`.

Not in this work: new SIMD code, the integrator, GPU builds (refused with a message).
