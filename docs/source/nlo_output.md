# NLO outputs

```text
generate p p > t t~ [QCD]
output my_ttbar
launch
```

The matrix elements of an NLO output (the real emission, the Born and the virtual)
are those of MadMatrix, the C++ code of the MG7 leading-order outputs. The rest of the
calculation (subtraction, integration, events) is the Fortran code of MG5_aMC@NLO,
and the run is still set by `Cards/run_card.dat`.

## Fortran matrix elements

```text
output mcatnlo_fortran my_ttbar
```

writes the generated Fortran matrix elements of MG5_aMC@NLO. The results agree
within their statistical errors; the same `iseed` does not give the same events.

`output` chooses Fortran by itself, with a warning that gives the reason, for what
MadMatrix cannot evaluate:

- polarised particles, such as `w+{0}`;
- particles of spin 3/2 or 2;
- virtuals with Majorana fermions, and external particles that are colour sextets;
- some models: couplings that depend on the scale in another way than through
  alpha_s or `running.py`, or functions without a C++ form;
- `set OLP GoSam` and `set loop_optimized_output False`;
- `--ewsudakov` with parameters that run.

`output my_ttbar --me_exporter=mg7` stops instead of switching to Fortran.

## Flavour grouping

As at leading order, quarks and leptons that differ only by their flavour are merged:
`p p > e+ e- [QCD]` has one directory for `u u~` and `d d~`. There is less code to
generate and to compile. The events have physical flavours.

```text
set nlo_flavor_grouping False
generate p p > e+ e- [QCD]
```

gives separate directories for `u u~` and `d d~`, for the MadMatrix and the Fortran
outputs. The option acts on `generate`, not on `output`.

- `auto` (default) groups the processes of this page (`[QCD]`, `[QED]`,
  `[real=QCD]`). When the model or the process does not allow it (for example `/ b`
  with a massless b, or `--ewsudakov`), a message gives the reason and the process has
  physical flavours. The model then keeps them for the next processes: `import model`
  brings the grouping back. Loop-induced processes (`[noborn=QCD]`) are grouped for
  `output madevent`; their standalone outputs and `[virt=QCD]` keep physical flavours.
- `True` also groups the MadLoop standalone outputs, and stops when a process does not
  allow it.

Grouping makes fewer integration channels. To keep all the cores busy, event generation
is split in jobs of at most `nevt_job` events (run card, default 5000). For a very large
sample on a cluster, a larger value makes fewer jobs. `-1` gives one job per channel.

## Run card

The run card of a MadMatrix output has two more lines:

```text
  0 = vector_size
  auto = nlo_real_backend
```

`vector_size` is the number of points evaluated together. `0` is automatic: 16 for a
MadMatrix output, 1 for a Fortran one. New events from existing grids (`launch -o`)
need the value that made the grids.

`nlo_real_backend` is the instruction set: `scalar`, `simd_128`, `simd_256`,
`avx512y` or `simd_512`. `auto` is the best one of the machine that runs `launch`. For a
cluster with several types of nodes, choose one that they all have.

The matrix elements also use [helicity recycling](nlo_hel_recycling.md), which hidden
parameters turn off.

Default values for every output can go in `input/default_run_card_nlo.dat`. A Fortran
output ignores its `nlo_real_backend`. A run card without these lines, from an older
version, gets the default values.

### GPU

`cuda` and `hip` evaluate the real emission on a GPU; the rest stays on the CPU. Set
`vector_size` too: the automatic value is far too small for a GPU. The launch refuses
these backends for processes with several coupling orders, such as `[QCD QED]`, and
for models with parameters that run.
