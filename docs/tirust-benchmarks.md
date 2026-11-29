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

Campaign `tirust-654045fb-1` (TIRust `main` `654045f`, bridge method choice
off, shifted DP check pass), measured on a shared host. It requalifies the pin
move from `6ba4b53`, which brings oneloopmaster `a4b16f70`
(alphal00p/oneloopmaster#25), identities held to their rounding error and
amplification (huashengshao/TIRust#76, huashengshao/TIRust#80,
huashengshao/TIRust#82), the MPFR tiers' own lightlike tolerance
(huashengshao/TIRust#86) and seven-point raised powers
(huashengshao/TIRust#71). This campaign and `tirust-6ba4b531-1` are in the
workspace but not yet in a benchmark release; version 2 holds
`tirust-1c130a81-1`, whose `CURRENT_STATUS.md` describes the protocol.

- **Ordinary matrix:** 66/66 lanes pass `3e-6`; 54 also meet `1e-8`. Every
  per-point TIRust output of the eleven processes is bit-identical to
  `6ba4b53`. TIRust needs no genuine-QP rescue in any process.
- **Double-double gate (headroom 26):** 1,289,214 captured bridge calls replay
  bit for bit, and every DD-tier call (28,753, as at `6ba4b53`) agrees with
  256-bit evaluation within 1.7e-16. Qualified.
- **Pin-move replay:** the 16 recorded traces used for the previous pin move (about
  2.0 million calls) replayed at `6ba4b53` and at `654045f`. The eleven
  ordinary traces and the Zggg trace change no status, route or value. In the
  four stress captures, 228 calls move from the 256-bit to the 512-bit tier
  and 82 calls are newly refused; no phase-space point gains or loses a
  refusal. Against 1024-bit references, each of the 2,607 calls that
  `654045f` serves from the 256- and 512-bit tiers is within 2.1e-16; at
  `6ba4b53`, 138 of its 256-bit tier calls were more than 1e-10 off (up to
  8.4e-6), and the newly refused calls had been up to 2.2e-7 off.
- **Caches:** cache-off and a 1 MiB budget reproduce every bit at all 1,100
  ordinary points.
- **Stress (38 points):** the same classification as at `6ba4b53`, number for
  number. TIRust accepts 28 and refuses 10, and no accepted TIRust value is
  wrong. Two wrong values in the TIRust-first chain come from its CutTools
  fallback, which accepts them without TIRust too. The tier changes above
  occur only inside four soft-collinear points that TIRust refuses at both
  pins.
- **Cost:** per-point provenance (binary64 alone, DD or MPFR tiers) and the
  stability study are identical to `6ba4b53`. Replaying the recorded traces'
  TIRust calls, alternating the two pins on one core, the Zggg trace takes
  3.21 s in the tiers against 3.16 s, and the other traces change by -5% to
  +8%, within the noise of the shared host. `6ba4b53` had taken 12% longer
  than `1c130a81` on that Zggg replay. At `1c130a81`, with method choice off,
  TIRust took 5.5% (stock `check profile`) to 22% (default card) more time
  per Zggg point; that end-to-end figure was not remeasured. A precise local
  timing is optional and not a merge condition; the bundle's
  `LOCAL_FINAL_VALIDATION_TODO.md` describes it.
