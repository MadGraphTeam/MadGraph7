# MC@NLO–Δr in MadGraph7

Read the [implementation note](amcatnlo_deltar.pdf) or inspect its
[Typst source](amcatnlo_deltar.typ). The [numerical tables](data/README.md)
and Python scripts in this directory accompany this edition.
The clickable figure credits in the PDF refer to the development branch.
For the exact files behind a downloaded PDF use the same Git commit throughout.

## Matched jet selections and corrected fixed order

Only the fixed-order processes in the dated table have passed the joint
source and numerical checks. Exclude both earlier campaigns. The MINT
counter at wraparound required revision `0dab4e7121`. The separate
collinear Born guard in `816ddab0b8` prevents evaluating a missing
projection and initializing an empty helicity mask. A sampler-only
certificate is insufficient even for an earlier Higgs result.

The independent analysis and scale checks certify consistency of the
recorded estimates. Review the per-bin concentration diagnostics and
the W⁺jj rare-tail test before interpreting statistical precision.

Start with the [current report](buffered_benchmark.pdf), which also opens
the implementation note. Its [source](buffered_content.typ) reads the
[dated aggregate tables](data/buffered_benchmark.json). The snapshot reports
only available results. The proposed 5 GeV conventional generation cut and
5 → 10 GeV Δρ selection require independent checks at the 20 GeV analysis
edge. The 10–20 GeV panels are exploratory. With no required light Born
jet, Δρ uses the same events as Δr best.

For the NLO card and replay rules see the [options](../../../docs/source/nlo_delta_options.rst).
The [combined measurement](outer_measurement.md) covers the signed estimator,
audit and separate joint W⁺ FxFx study. The unmerged offsets do not apply
to the merged calculation. The support note in the current report explains
the weak-jet exemption and why the earlier ordinary W⁺j and W⁺jj hard samples
are excluded. Use only the interim or corrected merged release when updating
these data. An ordinary replacement requires a fresh manifest and new hard
files for both affected multiplicities.

To rebuild the two PDFs from the distributed files, run these commands here.

~~~sh
typst compile --jobs 1 buffered_benchmark.typ buffered_benchmark.pdf
typst compile --jobs 1 amcatnlo_deltar.typ amcatnlo_deltar.pdf
~~~

To update the tables, use the verified release directory, cache receipt,
and the matching frozen `fo-guarded-1` snapshot with its adjacent
`fo-snapshot.sha256`. Run the release verifier on the complete snapshot
before rebuilding. The report also checks both source digests, certificate
chain, combined rates, scale envelope and matched W⁺j signed allocations.
The technical integration tests require the sealed controls within the
snapshot. Keep the sibling `control-view` directory for signed showered
counts and independent rates. Both sets of controls must match the
released tables. Do not pool either with the primary predictions.

~~~sh
python3 -B campaign_snapshot.py STAGE --cache CACHE --fo-snapshot SNAPSHOT
python3 -B campaign_snapshot.py STAGE --cache CACHE --fo-snapshot SNAPSHOT --check
~~~

The independent hard-only weighted controls do not supply a fixed-order
coefficient or a showered result. The MC@NLO replay allocates signed
terms to the selected group's shower response.

Revision `932e6c4c66` handles formerly fatal ordered positive-over-zero
intervals in ordinary Δ. The driver records `DELTA_INTERVAL_ZERO_DEN`
and a fixed-line-weight probability bracket in `DELTA_INTERVAL_PI`.
Mode 3 uses a separate grid-training diagnostic.

## Earlier studies through 19 December 2026

The following section numbers refer to the earlier studies. Their original
cut choices and figures remain part of the implementation history. The nine
light-jet process rows in the earlier survey cannot be used as the new
fiducial predictions.


- Sections 1–55 introduce the local matching formula. Follow the first example
  through the signed sum rule, the ordering variable, shower continuation and
  first-order tests. The early benchmarks retain their own sample sizes and
  settings.
- Sections 56–63 describe radiation folding, averaging the two list labels,
  initial-state control variates and summing the native subtraction histories.
  They compare six prescriptions on 21 unmerged processes. Separate the change
  of radiation law from reductions in integration noise. Check the sign
  estimates before the unweighting bound as well as the events written.
- Sections 64–79b test the choice of integration rule, cost at fixed precision,
  sensitivity to the shower inputs, generation cuts and matching parameters.
  Independent reruns, paired replays and alternate parameter choices answer
  different questions. The error model and units are given with each study.
- Sections 80–84f follow the merged W⁺ sample from the hard rates to the
  signed rates and jet spectra after the matching veto. Each merging scale
  reuses the same hard events. Sections 83–84c show all eleven spectra.
  Section 84d compares their absolute rates using the bin covariances.
  Sections 84e–84f trace the signed rates, scale changes and sensitivity
  to the generation bound by hard multiplicity.

## The shared unmerged 32-site configuration

For a fresh NLO process directory, copy the [technical card](data/first_mode3_fks.dat)
to `Cards/FKS_params.dat` before integration. At the card-editing step of
an NLO+PS launch apply the [run-card commands](data/first_mode3.mg7). This
fragment contains the 33 shared settings for the earlier Δr best runs.
In the current study, apply the separate jet or offset inputs as appropriate. Supply the
model, process, beam energies, PDFs, scales, cuts, event count and seed
separately. Use nominal weights only and leave `store_rwgt_info` and
`fxfx_delta` false. Keep the same PYTHIA inputs for the first emission and
shower continuation.

Run `python3 first_setup.py` here to check the two files against the
[IDE 18 record](data/first_mode3_grid.txt). Its 39 integers encode the
version and integration settings, including the 4 × 4 × 2 lattice, exact
label average, both ISR controls and explicit history sum. Generate fresh
grids for a new prescription. A matching record alone says nothing about
the choice of PDFs or generation cuts. The merged comparison in §§80–84f
also uses `ickkw = 3`, `fxfx_delta = True` and an IDE 19 record of its own.

With the earlier validation archive available and the MadGraph7 root on
`PYTHONPATH`, run `python3 first_setup.py --archive PATH --parse-cards`.
This checks all 21 hard samples with the run-card parser and verifies their
compiled settings and grid records. The distributed FKS card drops trailing
spaces on four comment lines. The checker pins both the original file and
the distributed copy by SHA-256.

To try the commands without generating events, run the following from
this directory in a MadGraph7 environment. The test uses a temporary
process directory. It checks the launch-time editor, the saved run card
and the resulting Fortran include file. With `--archive PATH` it also
tries all 21 folded Δ run cards in private copies.

```sh
PYTHONPATH=../../.. python3 -B first_setup.py --check-editor
```

## Reproduction

With Typst and fonts installed, the fastest build uses the supplied SVGs.
Run from this directory.

```sh
typst compile --jobs 1 amcatnlo_deltar.typ report.pdf
```

To start with the tables alone, install NumPy and Matplotlib for Python 3 and
run the following command. The script redraws the figures in a temporary
directory, checks the numerical inputs and writes a new PDF.

```sh
python3 -B rebuild.py --output report-from-tables.pdf
```

Use `python3 -B rebuild.py --check` for a byte comparison of all the SVGs
and the PDF. The reference build uses Typst 0.15.1, NumPy 2.5.5 and
Matplotlib 3.11.2, with Libertinus Serif, Noto Sans, DejaVu Sans and
DejaVu Sans Mono. Different software or font versions can change the
output bytes. Both builds are offline.

The scripts with an optional `--archive` argument can also reconstruct
their input tables from the separate validation archive. That option
requires the corresponding study, analysis code and original sample
metadata. Neither build above needs the event files or the compute cluster.
See the [validation programs](../../../tests/validation/deltar/local_emission/README.md)
for instructions on repeating the underlying calculations.

## Optional matching and cut studies

The [weak-jet matching check](weak_matching.md) varies the FxFx
shower veto. The [outer jet measurement](outer_measurement.md)
partitions the combined hard records before unweighting.
Both options default to off. See the [NLO card instructions](../../../docs/source/nlo_delta_options.rst)
for the active settings and normalisation conventions.
