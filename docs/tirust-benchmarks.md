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

Campaign `tirust-6f470e14-1` (TIRust `main` `6f470e1`, bridge method choice
off, shifted DP check pass), measured on a shared host. It requalifies the pin
move from `654045f`, which brings oneloopmaster `870387c`
(huashengshao/TIRust#88): D0 next to a two-particle threshold through the
double-double kernels (alphal00p/oneloopmaster#28), D0 charts for boxes at
pseudo-thresholds (alphal00p/oneloopmaster#27, alphal00p/oneloopmaster#30,
alphal00p/oneloopmaster#31, alphal00p/oneloopmaster#32) and C0 that keeps its
MPFR precision at small invariants (alphal00p/oneloopmaster#33). This
campaign, `tirust-654045fb-1` and `tirust-6ba4b531-1` are in the workspace but
not yet in a benchmark release; version 2 holds `tirust-1c130a81-1`, whose
`CURRENT_STATUS.md` describes the protocol.

- **Ordinary matrix:** 66/66 lanes pass `3e-6`; 54 also meet `1e-8`, the same
  lanes as at `654045f`. The other reducers' outputs are bit-identical.
  TIRust's per-point outputs move only in `g g > t t~` (65 of 100 points, by
  at most 1.2e-13) and `e+ e- > t t~ a` (44 points, at most 5.5e-12), the
  processes with boxes next to a threshold. Its largest deviation from
  CutTools in `g g > t t~` goes from 7.45e-12 to 7.57e-12. Every point stays
  in binary64, and TIRust needs no genuine-QP rescue in any process.
- **Double-double gate (headroom 26):** 1,289,214 captured bridge calls replay
  bit for bit, and every DD-tier call (28,753, as at `654045f`) agrees with
  256-bit evaluation within 1.7e-16. Qualified.
- **Pin-move replay:** the 16 recorded traces (about 2.0 million calls),
  replayed at `654045f` and at TIRust `1813be2`, the tree that `6f470e1`
  merges, change no call's status or route and no point's refusals. Values
  move in 1,340 calls of five traces. In binary64 boxes next to a threshold
  (`e+ e- > t t~ a`, `g g > t t~` and the stress `e+ e- > t t~ a` capture), the
  scalar D0 stays within 6e-15 of 1024-bit references at both pins, and the
  tensor coefficients move by a median 1e-15 and at most 8.5e-10. Against the
  references, the largest error of these calls goes from 4.48e-9 to 4.63e-9;
  none is more than 1e-8 off at either pin. Calls from the 256- and 512-bit
  tiers move at the 1e-50 level. The campaign's installed bridge, replayed on
  the same traces, gives the same statuses, routes and errors.
- **Caches:** cache-off and a 1 MiB budget reproduce every bit at all 1,100
  ordinary points.
- **Stress (38 points):** the same classification as at `654045f`, number for
  number. TIRust accepts 28 and refuses 10, and no accepted TIRust value is
  wrong. Two wrong values in the TIRust-first chain come from its CutTools
  fallback, which accepts them without TIRust too.
- **Cost:** per-point provenance (binary64 alone, DD or MPFR tiers) and the
  stability table are identical to `654045f`; in the stability data, only
  TIRust's `g g > t t~` accuracies move, at the rounding level (at most
  4.3e-13 at both pins). Replaying the recorded traces with both pins side by
  side (minimum of three repeats), the Zggg trace takes 3.12 s in the tiers
  against 3.11 s, and the traces that take more than half a second change by
  +0.2% to +5%, within the noise of the shared host. `6ba4b53` had taken
  12% longer than `1c130a81` on that Zggg replay. At `1c130a81`, with method
  choice off, TIRust took 5.5% (stock `check profile`) to 22% (default card)
  more time per Zggg point; that end-to-end figure was not remeasured. A
  precise local timing is optional and not a merge condition; the bundle's
  `LOCAL_FINAL_VALIDATION_TODO.md` describes it.
