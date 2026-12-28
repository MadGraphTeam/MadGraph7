# Compile time of the NLO outputs of `--me_exporter=mg7`

Status (2026-12-28): done. The outputs of `--me_exporter=mg7` are compiled this way without any option, and the results
do not change.

Wall time of `compile MC` in seconds, the checks of the matrix elements and of the poles included (CPU time, user +
system, in brackets). 12 cores of a Xeon Silver 4214 (CascadeLake), GCC 13.3, exclusive node, local disk,
`loop_sm-no_b_mass`, flavour grouping, `vector_size` 16, reductions Ninja, COLLIER and CutTools:

| process | recycling: before | after | no recycling: before | after | Fortran output: before | after |
|---|---|---|---|---|---|---|
| `p p > e+ e-` | 189 (413) | **43** (339) | 151 (247) | **35** (268) | 95 (198) | **28** (198) |
| `p p > t t~` | 231 (676) | **48** (432) | 187 (387) | **37** (345) | 93 (172) | **32** (174) |
| `p p > e+ e- j` | 314 (1741) | **119** (1119) | 239 (1079) | **92** (892) | 140 (825) | **88** (768) |
| `p p > t t~ j` | 407 (2062) | **115** (1055) | 269 (1186) | **90** (839) | 153 (531) | **71** (526) |

The mg7 outputs now compile faster than the Fortran outputs did, those of `main` included (93, 97, 147 and 161 s). With
the same build, the Fortran output is still the fastest to compile: the mg7 one takes 1.0 to 1.3 times as long, and 1.3
to 1.6 times with recycling.

One run each. Three more runs of the first two processes before the change gave 179 to 182 s and 218 s. The
Fortran outputs have no flavour grouping: `p p > e+ e-` and `p p > e+ e- j` have twice as many P* directories there.

With NinjaRS as well (recycling on): 193 to 41 s for `p p > e+ e-` and 224 to 46 s for `p p > t t~`. Its library is read
by 2 links for the whole output, before by 2 for each virtual. Here a link took 1.5 s. The slow links that were seen on
another machine (EPYC 9655, library on a busy shared disk) were not reproduced, so what this gains there is not measured.

The run speed is the same. MC@NLO runs at the same seed, old and new in turn on an idle node, recycling on, mean CPU
time: 73.0 and 73.0 s for `p p > t t~` (5 runs each), 1124 and 1125 s for
`p p > e+ e- j` (3 runs each).

## Where the time went

`p p > t t~ j [QCD]` (44 `PMM_*` directories, recycling on, 12 cores), before:

- **One stage after the other.** The probes of helicity recycling, then the libraries of `Source`, then the common
  library, then the P* directories. Each stage ended on its longest file with the other cores idle.
- **One core per P* directory.** The run interface compiled the P* directories in parallel, each with a serial make.
  The virtual of the last directory was compiled alone. The libraries of the P* directory that writes the shared
  Born came before all the others.
- **The same code several times.** Every virtual compiled the reductions, the shims and the same loop routines, in
  double and in double-double, and linked its own copy of the reduction libraries: with NinjaRS, 397 MB read by each
  link. Several P* directories wrote the same real matrix element.
- **Everything again for the recycled code.** The whole build directory was removed when the filter changed.

## Design

### One pool of jobs: `SubProcesses/build.mk`

The run interface makes one call, `make -j N -f build.mk`. It covers `Source`, the executables of the P* directories
and the MadMatrix libraries. Each is a recursive make on the same jobserver, so a job that one of them leaves is used
by another. A Fortran output uses the same file, without the libraries.

- The executables open the MadMatrix libraries at run time (`dlopen`), so neither waits for the other.
- The libraries are listed once for the output (`nlo_libraries.mk`) and once per P* directory (`P*/nlo_real.mk`), and
  both include the same rules (`madmatrix_nlo.mk`). `make` by hand in a P* directory still builds what it needs. The
  run interface passes `NLO_LIBRARIES_EXTERNAL=1` there, so that two makes never write the same library.
- The checks (`test_ME`, `test_MC`, `check_poles`) and `gensym` run once everything is built, in parallel as before:
  they load libraries that several P* directories share.
- There are no stamps any more: make asks each library, whose own rules know its sources and options.

### Helicity recycling: only what changes is compiled again

The recycled code is known only once a program has run, the probe. It depends on the parameters, so no output can come
with it.

- **Split.** The recycled code is included by `SigmaKin.cc` and its chunks only. `umami.cc` read one macro of it, which
  is now a function of `SigmaKin.cc` (`sigmaKin_oneFlavorPages`). Every other object of a library is the same with and
  without recycling (`unrecycled_objects` in `madmatrix.mk`), and a change of filter removes `SigmaKin.o` and the
  chunks alone (`hel_recycling_filter.drop_objects`).
- **At launch** the first make compiles the probes, the virtuals, the executables and these unchanged objects. The
  second one compiles `SigmaKin.cc` and links. Nothing of the plain `SigmaKin.cc` is compiled for the libraries.
- **Cheaper probe.** It was the check program of a plain build. It is now one source, `HelRecyclingProbe.cc`, which
  includes the four files that it needs and stops after the initialisation: scalar, double precision. The Borns keep
  `NloBornData.h`: with it all the helicities are measured, without it one of each parity pair.
- Splitting `SigmaKin.cc` itself does not pay: on a first launch its plain version is never compiled for a library, and
  on the next ones the parts that recycling leaves alone take little of its time.

### The virtuals share what is the same: `SubProcesses/PMM_V`

- **Reductions.** `LoopVirtual.cc`, the Fortran shims and the reduction libraries are two shared libraries, for the
  double and the double-double build. Every virtual links them, so NinjaRS, Ninja, COLLIER and CutTools are read twice
  in all, and not twice per virtual. The two builds use an inline namespace each, since both are loaded by one process.
- **Loop routines.** The updaters of `LoopHelAmps_<model>.h` were most of the compile time of a double-double kernel,
  and the kernels of an output call mostly the same ones. They are extern templates, and `PMM_V/LoopRoutines_<n>.cc`
  defines each instantiation once. They were never inlined in the kernels (`MADMATRIX_LOOP_NOINLINE`), so the machine
  code of a kernel is the same.

### Identical reals

g g > t t~ j j is a real of four P* directories of p p > t t~ j. The directories of the reals do not name themselves, so
two that are the same matrix element have the same files. `_share_identical_reals` keeps the first one at the end of the
output, and the manifests and bridges of the others name it.

## What stays right after a change

Everything is asked of make at each launch, and the rules know what a file depends on. Checked at a fixed seed, each
time against the code before this change:

| check | result |
|---|---|
| `p p > e+ e-`, MC@NLO events and fixed order (macOS) | identical files |
| `p p > e+ e- j`, MC@NLO events and fixed order (Linux, no recycling) | identical |
| `p p > t t~`, MC@NLO events (Linux, recycling on) | identical |
| `p p > t t~ j`, MC@NLO events and fixed order (Linux, recycling on) | identical |
| `p p > t t~ j`, MC@NLO events (macOS) | identical |
| `p p > t t~` (Linux) and `p p > t t~ j` (macOS), fixed order | identical, but for one channel each, which had another number of jobs: the run interface splits them by the time that they took |
| relaunches of `p p > e+ e-` one after the other: same cards; other masses of the Z and the top; recycling off; reals only with `vector_size` 8; scalar backend; first cards again | identical at each step |
| filters of the recycled libraries, 27 directories | the same |
| poles against the Born, 20 points per P* directory | all pass |
| `p p > e+ e-` with the Fortran matrix elements | identical events and histograms (macOS) |
| generation with several workers (`low_mem_multicore_nlo_generation`) | same output |
| `output standalone_fortran --fks --limits` of `p p > e+ e-`, recycling on | builds and recycles its libraries; its 64 limit checks pass |
| an output that was moved | runs |

`tests/unit_tests/iolibs/test_nlo_build_rules.py` runs the makefiles of an output on stand-in directories that log each
make, with 8 jobs: each library once, the common libraries before those that link them, GPU reals with CPU Borns, the
order of the launch, and errors that stop it.

## Not done

- **Fortran of the P* directories.** About 30 % of what they compile is the same object in each. It is now the largest
  part of the CPU time. Sharing it means splitting the makefile of the P* directories, in the Fortran outputs too.
- **Precompiled header** (`PCH=1`, one per library): 7 % of the C++ with GCC, and one per library to write.
- `mc_born_support.f90` takes 12 to 18 s alone, and the executables wait for its module.
