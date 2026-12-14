# UMAMI provider

Build with the pyAmpliCol environment active:

```sh
make
make run
```

`rusticol-config --cflags` and `--libs` locate the installed native SDK. Set
`RUSTICOL_CONFIG=/absolute/path/to/rusticol-config` if needed. Build products go
to the sibling `.pyamplicol-api-build/<artifact>/umami` directory, not into the
artifact payload; override `BUILD_DIR` to choose another location.
`UMAMI_LIBRARY_DIR` and `UMAMI_LIBRARY_NAME` (`%` stands for the provider id)
put the libraries elsewhere under other names. Local symbols are stripped at
link time; `STRIP_FLAGS=` keeps them. The libraries link the SDK's tree-only
archive (`rusticol-config --tree`: no loop SDK and no Symbolica);
`SDK_ARCHIVE=` links the full one.

A single provider produces `libumami.so` and `umami_driver`. Multiple providers
produce `libumami_p0.so`, `umami_driver_p0`, etc.; select `PROVIDER=p0` with
`make run`. The provider metadata identifies the available providers and their
compatible external states: `metadata.json.gz` (gzip-compressed JSON; read it
with `gzip -dc metadata.json.gz` or Python's `gzip.open`) for a single provider;
with several, `metadata.json` is a plain JSON index naming each provider's
`providers/<id>/metadata.json.gz`. Artifacts generated with
`PYAMPLICOL_PAYLOAD_COMPRESSION=off`, and older ones, hold plain
`metadata.json` files instead. `pyamplicol.artifacts.umami.load_umami_documents`
reads either layout. The driver takes `ABSOLUTE_ARTIFACT [CHANNEL [FLAVOUR]]`
and evaluates a saved validation point.

The shared library statically includes Rusticol. The driver links only that
shared library, with a relative loader search path; keep the driver and library
together when moving them. Runtime does not require Python. Retain all artifact
files and their native evaluator dependencies. The matching SDK is needed only
when compiling the provider.

Unlike the standard parameter-card convention, `umami_initialize` requires the
absolute artifact directory in `param_card_path`. Saved defaults initialize each
independent handle; `umami_set_parameter` updates mutable model parameters through
Rusticol. Optional per-event alpha_s rescales the matrix element by
`(alpha_s / alpha_s_0)^k` when generation proved that every amplitude has one degree
in alpha_s (`alpha_s_power` in metadata); otherwise it is set temporarily for each
run of equal values and restored before returning.
The interface reports unsupported alpha_s when the model has no explicit mapping.
`UMAMI_META_MASSES` describes the saved default masses, not later handle-local
parameter changes.

Momenta use `input[event + stride*(particle + particle_count*component)]`, with
components `(E,px,py,pz)`. Channel and flavour indices are zero-based. The events
of a call are grouped by the runtime process and colour flow they evaluate, across
channels and flavours, and evaluated in native batches of up to 512 points; invalid
inputs are rejected before any evaluation. The returned
matrix element includes the native incoming averaging and identical-particle
normalization. It sums the artifact's available helicities. A random helicity
input produces only an informational label; it does not sample the matrix element.
Explicit helicity selection, random colour selection, diagrams and GPU streams
are not supported by this adapter. LC rows select physical additive colour flows;
NLC/full-colour rows use the complete contracted colour result, without a flow.
These contracted providers do not support colour-count metadata or colour-index
output; the corresponding capability query reports this explicitly.
Integration multiplicities in metadata are not silently included in the returned
matrix element. Consult metadata for restricted coverage and grouping assumptions.

UMAMI automatically groups proven equivalent contributions; there is no grouping
setting. Compact integration requires permutation-invariant, flavour-blind cuts
and observables, recorded in `grouping.assumptions` alongside contribution
counters. Identical-particle integration orbits are derived from final-state PDGs,
oriented physical colour topology and permutations that preserve available
helicity coverage. They do not add a reflection quotient or
exchange incoming beams. With complete LC coverage, `g g > g g g` has four
representatives for 24 physical colour contributions, each with integration
multiplicity six. Full colour remains one contracted contribution with no extra
factorial multiplier; native identical-particle normalization is already included.

Proven equivalent contributions with different physical final-state flavours
are also grouped. Equivalence uses model expressions and generated computation,
not equal default parameters or Standard Model-specific particle rules.
Unproved relations remain separate. The one exception is generation with
`--flavor-blind`: its ungenerated flavour-class members are evaluated through
their representative's runtime, and each provider exporting them records that
assumption in `grouping.assumptions`. With `process.flavor_unions`, every
flavour of a union is an assignment of its template's runtime (its own pairing
patterns, exact, no assumption beyond strict flavour blindness); the events of
all flavours and colour flows of one template share native calls.

Integration multiplicities require cuts invariant under the recorded particle
permutations; they are not factors for pointwise sums. Metadata retains physical
members and their momentum mappings. Arbitrary labelled-leg or species-sensitive
cuts require expanding those members and applying each cut to its physical
contribution. Grouping never assumes equal PDFs; physical incoming PDGs remain
oriented and retain their own PDF weights.

The public header is copied from MadGraph7's UMAMI interface. Its copyright and
license terms are retained in `UMAMI_LICENSE`; distribute that notice alongside
compiled providers. The pyAmpliCol adapter and driver are distributed under 0BSD.
