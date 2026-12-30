# Madgraph 4 GPU

This repository contains code developed in the context of porting the [MadGraph7](https://cp3.irmp.ucl.ac.be/projects/madgraph/) event generator software onto GPU platforms and vector instructions on CPUs. MadGraph7 is able to generate code for various physics processes in different programming languages (Fortran, C, C++). The code generated in this repository in "epochX" of the MadGraph7 generator allows to also produce source code for those physics processes to run on GPU and CPU platforms. 

## Matrix elements of the NLO outputs

The MadMatrix exporter writes all the matrix elements of an NLO output (the user page
is `docs/source/nlo_output.md`):

```text
generate p p > t t~ [QCD]
output /path/to/output
```

The subtraction, the integration and the event writing are in Fortran. The loops are
reduced by the libraries that MadLoop uses (Ninja, COLLIER, CutTools, ...).
`SubProcesses` has one library per distinct matrix element, where `<b>` is the number
of the Born:

| Directory | Matrix element |
|---|---|
| `PMM_B<b>_R<r>` | real emission |
| `PMM_B<b>_B` | Born, with its colour links and spin correlations; in `EWSudakov/`, the amplitudes of `--ewsudakov` |
| `PMM_B<b>_C<k>` | the other Borns of a mixed QCD and QED correction |
| `PMM_B<b>_V` | virtual (`PMM_V`: what the virtuals share) |

The Fortran code calls the reals through a bridge (`libnlo_real_bridge.so`) and the
others through a loader. There is no Fortran copy: a library that does not load, or an
evaluation that fails, stops the run. A process that MadMatrix cannot evaluate is
refused at output (`MadMatrixRefusal`). The output is then written with the generated
Fortran matrix elements, as by `output mcatnlo_fortran`, unless `--me_exporter=mg7`
asks for MadMatrix. See `dev/notes/nlo_mg7_fortran_free_phase3e.md`.

The integration evaluates `vector_size` points together (run card; `--vector_size=<n>`
of `output` sets its value in the card). Inactive lanes are compacted before one batch
call per physical FKS row and restored to their original lanes afterwards. The default
0 is resolved at launch: 16 for these outputs, 1 for a Fortran one. For a GPU set a
much larger value.

The real-emission backend is the run-card setting `nlo_real_backend`, which
defaults to `auto` (the best CPU backend of the machine). Other values are
`scalar`, `simd_128`, `simd_256`, `avx512y`, `simd_512`, `cuda`, and `hip`. When the run is
compiled, the run interface builds the MadMatrix libraries for that backend
and compiles it into the generated wrapper. The choice is therefore recorded
in the run banner and does not depend on the environment of (cluster) jobs.
Libraries for several backends can coexist in one output. For example, in
`Cards/run_card.dat`:

```text
  avx512y = nlo_real_backend
```

There is no run-time override: an executable always uses the backend it was
compiled with. To change the backend, edit the run card and relaunch (the run
interface recompiles). `launch` of an `output standalone_fortran --fks --limits`
output made with `--me_exporter=mg7` reads the same run-card setting for its
limit test. A manual build can set `NLO_REAL_RUNTIME_BACKEND` (and
optionally `NLO_REAL_BACKEND` for the libraries built) on the `make` command
line.

Two hidden run-card entries, `True` by default, turn off helicity recycling
(each wavefunction is computed once for all the helicities that share it, and
the amplitudes that vanish are skipped), which the CPU backends use:

```text
  False = hel_recycling_real   ! real emission
  False = hel_recycling_born   ! Born, colour links, spin correlations, other counterterms
```

`update hel_recycling`, in the question that edits the cards, shows them. The
results do not change. What vanishes is measured at launch, at the parameters
of the run, and only the libraries for which that (or an entry) changed are
built again; `--nocompile` refuses a run card whose entries are not those of the
last build. A process that cannot be recycled (several amplitude orders,
parameters that `running.py` evolves) keeps the plain code.
`output --hel_recycling=False` leaves the recycled code out altogether.
See `dev/notes/nlo_madmatrix_helicity_recycling.md`.

`MG7_NLO_REAL_PARAM_CARD` and `MG7_NLO_REAL_LIBRARY_DIR` override the default
locations. Otherwise they are resolved relative to `libnlo_real_bridge.so`, which
keeps a moved generated tree usable. The default card is
`Source/param_card_compiled.dat`, not `Cards/param_card.dat`: `treatcards` writes
it with `param_card.inc`, so it has the values the Fortran compiles (an NLO run
sets some widths to zero, and all of them with `--ewsudakov`). A run with
`--nocompile` first puts back the card its executable was compiled with: the
makefile of a `P*` directory keeps it with each executable that it links
(`<executable>.param_card.dat`). A cluster job that runs in a directory of its
own on the node (`cluster_temp_path`, Condor) takes these files with it, from the
two variables if they are set (`madmatrix_job_files` in
`madgraph/interface/amcatnlo_run_interface.py`): the libraries of the reals, of the
Born and of the virtual, and the card. `ajob*` then sets the variables to the
copies. Such a job stops if one of the files is missing. `MG7_NLO_REAL_TRACE=1` prints the selected
backend and each physical-row batch size. The ordinary subprocess `make clean`
target removes the bridge, stamps, objects, and process libraries for every built
backend.

`cuda` and `hip` are for the reals. The Born and the virtual are evaluated on the CPU,
with the best backend of the machine. The launch refuses a GPU backend when a real
matrix element has several squared orders, which the GPU kernels do not return, or
uses parameters that `running.py` evolves (`gpu_refusal`). GPU evaluation is
synchronous at the bridge boundary: the call returns only after output has been copied
back to host memory. Production OpenMP parallel amplitude calls remain disabled.
