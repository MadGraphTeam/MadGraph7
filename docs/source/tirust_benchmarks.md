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

Campaign `tirust-e4f03f1b-1` (TIRust `main` `e4f03f1`, bridge method choice
off, shifted DP check pass), measured on a shared host. It requalifies the pin
move from `adb16fc`, which brings huashengshao/TIRust#110: TIRust used to
refuse two bound states of unequal constituents (`Bc+ Bc-` pairs), and now
has a closed form for dotted threshold bubbles of unequal masses, holds
cancelled shift components to the largest component's rounding in its
affine-relation test, and refuses a dependent identity only above 16 times
the inputs' rounding. Only `direct/exec.rs` changes; oneloopmaster stays at
`cb60f3d`, and the poles-only patch moves only its hunk offsets. The
previous step, `adb16fc` (campaign `tirust-adb16fc2-1`,
huashengshao/TIRust#92), had brought oneloopmaster `cb60f3d`: binary64
masters in which a light massive propagator meets an invariant on the shell
of the heavier line it joins go through the double-double kernels
(alphal00p/oneloopmaster#35). Before it, `cfa617f` (campaign
`tirust-cfa617fe-1`, oneloopmaster `fb2e118`, huashengshao/TIRust#90) and
`6f470e1` (campaign `tirust-6f470e14-1`, oneloopmaster `870387c`,
huashengshao/TIRust#88) had brought binary64 B0 and C0
(alphal00p/oneloopmaster#34) and D0 (alphal00p/oneloopmaster#28) next to a
two-particle threshold of two massive propagators through the double-double
kernels, D0 charts for boxes at pseudo-thresholds
(alphal00p/oneloopmaster#27, alphal00p/oneloopmaster#30,
alphal00p/oneloopmaster#31, alphal00p/oneloopmaster#32) and C0 that keeps its
MPFR precision at small invariants (alphal00p/oneloopmaster#33). This
campaign, `tirust-adb16fc2-1`, `tirust-cfa617fe-1`, `tirust-6f470e14-1`,
`tirust-654045fb-1` and `tirust-6ba4b531-1` are in the workspace but not yet
in a benchmark release; version 2 holds `tirust-1c130a81-1`, whose
`CURRENT_STATUS.md` describes the protocol.

- **Ordinary matrix:** 66/66 lanes pass `3e-6`; 54 also meet `1e-8`, the same
  lanes as at `adb16fc`. Every per-point output of every reducer, TIRust
  included, is bit-identical to `adb16fc`. TIRust's largest deviation from
  CutTools in `g g > t t~` stays 7.57e-12. Every point stays in binary64, and
  TIRust needs no genuine-QP rescue in any process.
- **Double-double gate (headroom 26):** 1,289,214 captured bridge calls replay
  bit for bit, and every DD-tier call (28,753, as at `adb16fc`) agrees with
  256-bit evaluation within 1.7e-16. Qualified. The captured calls themselves,
  inputs and output tensors, are identical to `adb16fc`'s.
- **Pin-move replay:** the 16 recorded traces (1,988,984 DP calls, and 6,680
  QP calls in the four stress traces), replayed at TIRust `9b15fe4` and at
  `9b15fe4` plus `e24035b`, the tree that `e4f03f1` merges, change no call's
  status, route or value, no point's refusals and no QP call's status. That
  replay goes through the onia_loop bridge, which the `Bc+ Bc-` traces need;
  the pole kernels are unchanged. On onia_loop's `Bc+ Bc-` traces, `9b15fe4`
  serves no call, and `e24035b` serves 178 of 178 DP calls and 236 of 241 QP
  calls.
- **Caches:** cache-off and a 1 MiB budget reproduce every bit at all 1,100
  ordinary points.
- **Stress (38 points):** the same classification as at `adb16fc`, number for
  number, and every value that both campaigns produced is bit-identical.
  TIRust accepts 28 and refuses 10, and no accepted TIRust value is wrong. Two
  wrong values in the TIRust-first chain come from its CutTools fallback,
  which accepts them without TIRust too. Two forced quad-precision diagnostic
  runs that hit their one-hour limit at `adb16fc` finished this time, in 56
  and 59 minutes on the loaded host: CutTools at the `u u~ > z z g g`
  threshold point, with `cfa617f`'s values byte for byte, and NinjaRS at the
  `e+ e- > mu+ mu- a a` soft-collinear point, with the values of
  `tirust-9a781998-1`, the last campaign in which it finished. Neither calls
  TIRust. The other seven hangs are the same runs as at `adb16fc`.
- **Cost:** per-point provenance (binary64 alone, DD or MPFR tiers), the
  stability table and its per-point data are identical to `adb16fc`.
  Replaying the recorded traces at `9b15fe4` and `9b15fe4` plus `e24035b`
  (one pass), the Zggg trace takes 7.53 s in the tiers against 7.57 s, and the
  total replay time of the traces that take more than half a second changes
  by -28% to +33%, the noise of the shared host. At `adb16fc`, TIRust's
  documentation of its light-line test quoted, where the test catches a light
  line, about 0.4 ms instead of 19 µs for a box, 77 µs instead of 4 µs for a
  triangle and 6 µs instead of 0.2 µs for a bubble; elsewhere the test adds
  about 160 to 740 retired instructions per master call. `6ba4b53` had taken
  12% longer than `1c130a81` on the Zggg replay. At `1c130a81`, with method choice off,
  TIRust took 5.5% (stock `check profile`) to 22% (default card) more time
  per Zggg point; that end-to-end figure was not remeasured. A precise local
  timing is optional and not a merge condition; the bundle's
  `LOCAL_FINAL_VALIDATION_TODO.md` describes it.
