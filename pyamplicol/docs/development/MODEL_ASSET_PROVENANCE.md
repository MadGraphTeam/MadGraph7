---
title: "Model Asset Provenance"
nav_order: 6
parent: "Development Documentation"
---
<!-- SPDX-License-Identifier: 0BSD -->
# Model Asset Provenance

Package-owned model assets live in `src/pyamplicol/assets/models`. Their exact
upstream revisions and file checksums are recorded next to the payloads in
`PROVENANCE.toml` and `MANIFEST.sha256`; no duplicate top-level asset tree is
used.

| Asset | Origin | Intended notice | Port status |
|---|---|---|---|
| Built-in SM, with or without HEFT | Original pyAmpliCol model implementation (`pyamplicol.models.builtin`, `pyamplicol._internal.sm_heft`) | 0BSD | Code-backed, no asset file |
| SM UFO 1.3 | FeynRules UFO by N. Christensen and C. Duhr, distributed through GammaLoop | Preserve authorship, UFO/FeynRules provenance, and all upstream notices | Extracted and manifest-covered |
| Scalar UFO | Model by Valentin Hirschi, generated with FeynRules 1.7.69 and distributed through GammaLoop | 0BSD for original model material; preserve generated UFO helper attribution | Extracted with deterministic static defaults |
| Scalar-gravity UFO | Model by Valentin Hirschi, generated with FeynRules 1.7.69 and distributed through GammaLoop | 0BSD for original model material; preserve generated UFO helper attribution | Extracted with deterministic static defaults |
| loop_sm | MadGraph5_aMC@NLO 3.7.0 | MadGraph5_aMC@NLO license | Every UFO module and restriction card byte for byte |
| loop_qcd_qed_sm, loop_qcd_qed_sm_Gmu | UFOmodeldb commit `6ca4b120` (QCD+QED loop models by H.-S. Shao) | MadGraph5_aMC@NLO license | With the model patch of UFOmodeldb issue 1; the Gmu modules converted to Python 3 |
| Serialized JSON | Deterministic `ufo-model-loader` serialization of the corresponding UFO | Same terms and provenance as source UFO; loader is MIT | Regenerated and manifest-covered |

The SM UFO contains `build_restrict.py` from MadGraph5_aMC@NLO, and the loop
models are distributed with it. Its license is included as
`licenses/MadGraph5_aMCatNLO.txt`; model, GammaLoop, and loader
provenance are recorded separately so generated JSON does not obscure the
terms of its source UFO.

<a id="before-extraction"></a>
The extraction of the SM, scalar, and scalar-gravity models:

1. Inventories 66 payload files from the pinned source.
2. Excludes caches, interpreter output, symlinks, and host paths.
3. Freezes scalar model environment switches to their historical defaults.
4. Regenerates JSON with `ufo-model-loader` 0.1.8 and records both source and
   package hashes.
5. Records each deterministic transformation in
   `model-assets/TRANSFORMATIONS.md` and verifies all package payloads through
   `MANIFEST.sha256`.

The loop models are copied from their upstream distributions; their
transformations are in the same table and in `PROVENANCE.toml`.

Numerical UFO/JSON/compiled-model parity remains an integration gate owned by
the model compiler rather than an asset-copying claim.

## Prepared Models

The shipped prepared models (`built-in-sm` and `built-in-sm-heft`) are build
products of these sources, not model assets. What binds a pack (the runtime
physics version, the model-compiler digest and the files it covers, the
dependency ABIs) and how the packs are regenerated is in
[Shipped Prepared Models](PACKAGING_CONTRACT.md#shipped-prepared-models) of the
packaging contract.
