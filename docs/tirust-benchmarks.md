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

Campaign `tirust-cfa617fe-1` (TIRust `main` `cfa617f`, bridge method choice
off, shifted DP check pass), measured on a shared host. It requalifies the pin
move from `6f470e1`, which brings oneloopmaster `fb2e118`
(huashengshao/TIRust#90): binary64 B0 and C0 next to a two-particle threshold
of two massive propagators through the double-double kernels
(alphal00p/oneloopmaster#34), as D0 since alphal00p/oneloopmaster#28. The
previous step, `6f470e1` (campaign `tirust-6f470e14-1`), had brought
oneloopmaster `870387c` (huashengshao/TIRust#88): D0 next to a threshold
through the double-double kernels, D0 charts for boxes at pseudo-thresholds
(alphal00p/oneloopmaster#27, alphal00p/oneloopmaster#30,
alphal00p/oneloopmaster#31, alphal00p/oneloopmaster#32) and C0 that keeps its
MPFR precision at small invariants (alphal00p/oneloopmaster#33). This
campaign, `tirust-6f470e14-1`, `tirust-654045fb-1` and `tirust-6ba4b531-1` are
in the workspace but not yet in a benchmark release; version 2 holds
`tirust-1c130a81-1`, whose `CURRENT_STATUS.md` describes the protocol.

- **Ordinary matrix:** 66/66 lanes pass `3e-6`; 54 also meet `1e-8`, the same
  lanes as at `6f470e1`. Every per-point output of every reducer, TIRust
  included, is bit-identical to `6f470e1`. TIRust's largest deviation from
  CutTools in `g g > t t~` stays 7.57e-12 (7.45e-12 at `654045f`). Every point
  stays in binary64, and TIRust needs no genuine-QP rescue in any process.
- **Double-double gate (headroom 26):** 1,289,214 captured bridge calls replay
  bit for bit, and every DD-tier call (28,753, as at `6f470e1`) agrees with
  256-bit evaluation within 1.7e-16. Qualified.
- **Pin-move replay:** the 16 recorded traces (1,988,984 calls), replayed at
  `6f470e1` and at TIRust `6eb5d3c`, the tree that `cfa617f` merges, change no
  call's status or route and no point's refusals. Values move in 8 calls only:
  rank-2 bubbles of the stress `e+ e- > t t~ a` capture at the `t t~`
  threshold, with `s = 4 m_t^2 (1 + 2.0e-7)` and `4 m_t^2 (1 + 5.6e-15)`.
  Against 1024-bit references, they go from up to 2.0e-10 to within 2.1e-16.
  The boxes that moved at `6f470e1` are bit-identical, and the regenerated pole
  kernels are byte-identical. The campaign's installed bridge, replayed on the
  same traces, gives the same statuses, routes and errors.
- **Caches:** cache-off and a 1 MiB budget reproduce every bit at all 1,100
  ordinary points.
- **Stress (38 points):** the same classification as at `6f470e1`, number for
  number. TIRust accepts 28 and refuses 10, and no accepted TIRust value is
  wrong. Two wrong values in the TIRust-first chain come from its CutTools
  fallback, which accepts them without TIRust too.
- **Cost:** per-point provenance (binary64 alone, DD or MPFR tiers), the
  stability table and its per-point data are identical to `6f470e1`.
  Replaying the recorded traces with both pins side by side (minimum of three
  repeats), the Zggg trace takes 3.19 s in the tiers against 3.27 s, and the
  traces that take more than half a second change by -15% to +12%, in both
  directions, within the noise of the shared host. TIRust's documentation of
  the change quotes, next to a threshold, about 42 µs instead of 3.2 µs for a
  native triangle and 3.0 µs instead of 0.14 µs for a native bubble; elsewhere
  the threshold test costs 45 to 240 retired instructions per master call.
  `6ba4b53` had taken 12% longer than `1c130a81` on the Zggg replay. At
  `1c130a81`, with method choice off, TIRust took 5.5% (stock `check profile`)
  to 22% (default card) more time per Zggg point; that end-to-end figure was
  not remeasured. A precise local timing is optional and not a merge
  condition; the bundle's `LOCAL_FINAL_VALIDATION_TODO.md` describes it.
