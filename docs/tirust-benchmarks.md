# MadLoop TIRust benchmark report

The report, its Typst sources, every benchmark campaign, the physical cards,
frozen phase-space points, stability data and earlier experiments are
distributed in the
[benchmark release](https://github.com/huashengshao/TIRust/releases/tag/madloop-tirust-benchmarks-v2),
not in the MadGraph source tree. The
[PDF](https://github.com/huashengshao/TIRust/releases/download/madloop-tirust-benchmarks-v2/benchmark.pdf)
is available separately for reading.

Download
[`madloop-tirust-benchmark-e0f51afcef.tar.xz`](https://github.com/huashengshao/TIRust/releases/download/madloop-tirust-benchmarks-v2/madloop-tirust-benchmark-e0f51afcef.tar.xz).
Its SHA256 is:

```text
313659fcfa5ca2c66b8c096de6f36c99ffb4b09b85863885f7d35474df3e8e8b
```

Version 2 is
[version 1](https://github.com/huashengshao/TIRust/releases/tag/madloop-tirust-benchmarks-v1)
plus campaign `tirust-1c130a81-1`. It was built from the restored workspace at
source revision `e0f51afcef`. Version 1 is byte-identical to source revision
[`5298fd3066`](https://github.com/MadGraphTeam/MadGraph7/tree/5298fd3066fe31cf27cd9005c21ca65c26eaab8e/docs/benchmarkfolder),
which the tag `madloop_tirust-evidence-2026-11-17` keeps. Older evidence
capsules and report builders are in the tag
`madloop_tirust-evidence-2026-11-13`. The bundle's `RELEASE.md` describes its
contents, and `RELEASE-PROVENANCE.json` lists the files that differ from
version 1 and the files it adds.

## Restoring the workspace

The benchmark tools (`tools/tirust_*`) read and write the workspace
`docs/benchmarkfolder`, which git ignores. Restore it before a requalification,
a timing run or a report build:

```sh
python3 -B tools/tirust_benchmark_bundle.py restore
python3 -B -m unittest discover -s docs/benchmarkfolder/tests
```

`restore` downloads the pinned release (or takes `--archive PATH`), checks its
SHA256 against `tools/tirust_benchmark_bundle.json`, keeps identical files and
refuses to overwrite changed ones. Over a version-1 workspace, add `--force`
for the seven files that version 2 changes. `verify` checks the workspace
against its `SHA256SUMS`. A new campaign is written into the workspace and
published as a new bundle version (`build --workspace`).

## Current results

Campaign `tirust-adb16fc2-1` (TIRust `main` `adb16fc`, bridge method choice
off, shifted DP check pass), measured on a shared host. It requalifies the pin
move from `cfa617f`, which brings oneloopmaster `cb60f3d`
(huashengshao/TIRust#92): binary64 masters in which a light massive
propagator meets an invariant on the shell of the heavier line it joins (an
electron or muon line beside heavy ones, a soft or collinear singularity that
only the light mass regulates) go through the double-double kernels
(alphal00p/oneloopmaster#35). The previous steps, `cfa617f` (campaign
`tirust-cfa617fe-1`, oneloopmaster `fb2e118`, huashengshao/TIRust#90) and
`6f470e1` (campaign `tirust-6f470e14-1`, oneloopmaster `870387c`,
huashengshao/TIRust#88), had brought binary64 B0 and C0
(alphal00p/oneloopmaster#34) and D0 (alphal00p/oneloopmaster#28) next to a
two-particle threshold of two massive propagators through the double-double
kernels, D0 charts for boxes at pseudo-thresholds
(alphal00p/oneloopmaster#27, alphal00p/oneloopmaster#30,
alphal00p/oneloopmaster#31, alphal00p/oneloopmaster#32) and C0 that keeps its
MPFR precision at small invariants (alphal00p/oneloopmaster#33). This
campaign, `tirust-cfa617fe-1`, `tirust-6f470e14-1`, `tirust-654045fb-1` and
`tirust-6ba4b531-1` are in the workspace but not yet in a benchmark release;
version 2 holds `tirust-1c130a81-1`, whose `CURRENT_STATUS.md` describes the
protocol.

- **Ordinary matrix:** 66/66 lanes pass `3e-6`; 54 also meet `1e-8`, the same
  lanes as at `cfa617f`. Every per-point output of every reducer, TIRust
  included, is bit-identical to `cfa617f`. TIRust's largest deviation from
  CutTools in `g g > t t~` stays 7.57e-12. Every point stays in binary64, and
  TIRust needs no genuine-QP rescue in any process.
- **Double-double gate (headroom 26):** 1,289,214 captured bridge calls replay
  bit for bit, and every DD-tier call (28,753, as at `cfa617f`) agrees with
  256-bit evaluation within 1.7e-16. Qualified.
- **Pin-move replay:** the 16 recorded traces (1,988,984 calls), replayed at
  `cfa617f` and at TIRust `60e71a9`, the tree that `adb16fc` merges, change no
  call's status, route or value and no point's refusals. Leptons and light
  quarks are massless in every trace; the only light massive line is the b
  quark, in pure b loops with gluon, Z or H legs. The regenerated pole kernels
  are byte-identical. The campaign's installed bridge, replayed on the same
  traces, gives the same statuses, routes and errors.
- **Caches:** cache-off and a 1 MiB budget reproduce every bit at all 1,100
  ordinary points.
- **Stress (38 points):** the same classification as at `cfa617f`, number for
  number. TIRust accepts 28 and refuses 10, and no accepted TIRust value is
  wrong. Two wrong values in the TIRust-first chain come from its CutTools
  fallback, which accepts them without TIRust too. One diagnostic run,
  CutTools in forced quad precision at the `u u~ > z z g g` threshold point,
  hit its one-hour limit during the warm-up on ordinary points on the loaded
  host (58 minutes at `cfa617f`) and is recorded as a hang; rerun outside the
  campaign, it gives `cfa617f`'s values byte for byte.
- **Cost:** per-point provenance (binary64 alone, DD or MPFR tiers), the
  stability table and its per-point data are identical to `cfa617f`.
  Replaying the recorded traces with both pins side by side (minimum of three
  repeats), the Zggg trace takes 7.44 s in the tiers against 7.14 s, and the
  total replay time of the traces that take more than half a second changes
  by -7% to +28%; a five-repeat rerun of the Zggg trace and the two
  `u u~ > z g g` traces gave -37%, -24% and -23% instead, so these
  differences are the noise of the shared host. TIRust's documentation of
  the change quotes, where its test catches a light line, about 0.4 ms
  instead of 19 µs for a box, 77 µs instead of 4 µs for a triangle and 6 µs
  instead of 0.2 µs for a bubble; elsewhere the test adds about 160 to 740
  retired instructions per master call. `6ba4b53` had taken 12% longer than
  `1c130a81` on the Zggg replay. At `1c130a81`, with method choice off,
  TIRust took 5.5% (stock `check profile`) to 22% (default card) more time
  per Zggg point; that end-to-end figure was not remeasured. A precise local
  timing is optional and not a merge condition; the bundle's
  `LOCAL_FINAL_VALIDATION_TODO.md` describes it.
