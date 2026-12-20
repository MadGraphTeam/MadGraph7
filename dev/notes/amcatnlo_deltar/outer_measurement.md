# Jet cuts on the combined first-emission measure

The unmerged implementation follows the question in *MC@NLO
generation cuts*, v001, pp. 8–12. It applies a second measurement
to completed records as in the partition underlying Eq. (36).
It uses the existing Δr emission kernel. It does not substitute
the different competing rate of Eq. (19).

Let \(c\) be the jet test inside the integration, \(h\) the test
applied to the records, and \(B,R\) subscripts for the actual
Born and real kinematics. Here \(h c=h\). At fixed underlying
Born phase space and flavour, let \(N_c\) denote the signed
folded sum, and \(a_{ci}\) each combined weight in either radiative
class W or F. Index \(i\) includes the appropriate history and
site, with measure factors included. Before unweighting,

\[
 S_{0c}=N_c-\sum_i a_{ci},\qquad
 \sigma_4[A]=\int d\Phi_B\,\mathbb E\!\left[
  h_B N_c A_0+
  \sum_i a_{ci}\left(h_{Ri} A_i-h_B A_0\right)\right].
\]

The sum over underlying flavours is implicit. Each \(A\) is the
conditional response (including the shower) to the indicated record
with its original continuation scales. Replacing \(h\) by \(1-h\)
gives sample 5. Their sum is inclusive at the internal cut. Samples
1 and 2 partition only the real carriers. Sample 3 contains every
empty carrier. With a positive jet threshold outside the integration
the two real contributions are complementary to one another, not
to the no-emission sample. A restricted sample must retain its own
integral and absolute normalisation.

## Accuracy and limitations

With the same threshold twice there is no new support on the real
side in this unmerged kernel. A real mark requires its outer
type-1 carrier to have passed the internal real cut. A jet veto at
that threshold cannot cure a large negative projected weight at the
Born boundary. Lowering the internal threshold moves this boundary.
The resulting prescription changes the distribution of the signed
sum among emitted and empty records.

With a common expansion of hard and evolution inputs, the resolved
first-order W and F contributions add to \(c_R R\), with \(R\)
the physical real density. Applying the common cut gives
\(h_R c_R R=h_R R\). Using only the passing real records would
omit the no-emission term. At finite resolution let \(U_t\) be
the indicator for projection onto the empty record at internal test
\(t\) (positive Born deposit and emission scale at or below the
resolution). The unresolved part of the first-order difference
between a loose internal cut and the nominal one is then

\[
 \int d\Phi_R\,R\left[
    h_B (U_c c_R-U_h h_R) A_0
    -h_R (U_c-U_h) A_R\right].
\]

Here the projected Born test is nested, the same resolution and
Born map are used and the non-real projected terms agree after
multiplication by \(h_B\). The integrand vanishes on common
support if the projection indicators agree. Boundary migrations
and finite resolution require a dedicated check. A lower sign
fraction in sample 4 alone does not establish equality of two
fiducial cross sections, even at first order. The signed rates of
discarded events entering the selection after showering address a
separate question.

## Audit and replay

* `deltar_local.f` calls `outer_partition` after the cancellations
  on each list draw. It uses the original massless light-parton
  momenta, compact Born ordering and lab boost. The cut is applied
  before the optional mass reassignment in the LHE writer.
* A positive threshold writes `DRJET 1` (passing real), `2` (failing
  real) or `3` (all empty) alongside the existing `DR3` marker.
  In particular, a tag of 3 in sample 0 cannot identify the
  pre-reshuffling pass decision on the empty event.
* With the MINT audit active, `outer_audit.dat` contains the stream,
  hit indicator, selected absolute and signed weights, followed by
  signed and absolute pairs for all empty, passing W, passing F,
  failing W and failing F. All weights are divided by the pre-hit
  bound. The last five pairs precede selection. Recover the selected
  empty pair in sample 4 by subtracting the two passing real pairs
  from the selected signed and absolute pair, in that order.
  The inclusive class columns in `first_audit.dat` continue to
  describe the measure before restriction.
* A selected integration adds IDE 20 to the grid file. Version 1
  covers samples 1–3 and version 2 covers 4–5. The record contains
  the sample, the light-flavour limit and the exact floating point
  representations of both cuts, algorithm, radius and eta limit.
  Changing a selected envelope requires reintegration. Inclusive
  annotations at fixed internal cut leave IDE 18 unchanged.

## Legacy table in adaptation

Mode 3 uses the tabulated Δ factor as an importance-sampling
proxy during MINT stage 0. The physical integration and the event
generator already skip that lookup. A finite-statistics table can
contain an isolated positive entry followed by an all-zero rectangle
even at correctly ordered scales. In this case the proxy uses a unit
factor for that interval alone when the numerator lies in (0, 1]
and the denominator is zero. Each occurrence prints
`DELTA_GRID_ZERO_DEN` with the leg, flavour, dipole type, scales,
mass and numerator. The zero-over-zero convention remains zero.
Ordinary Δ keeps the strict check in all stages.

The unit factor is a bounded choice for training a grid. It does not
reconstruct a physical Sudakov probability. Comparing runs on newly
adapted grids still requires checking efficiency, clipping, grid
dependence and the distribution of the accepted records.

## Optional reference and gaps

For unmerged mode 3 samples 4 and 5, the Python run card accepts
`deltar_reference_ptj`, `deltar_outer_buffer` and
`deltar_inner_buffer` in GeV. With all three zero, the existing
absolute settings apply. With positive inputs, the thresholds are
\(h=T_{\rm ref}-b_{\rm outer}\) and \(c=h-b_{\rm inner}\).
See `docs/source/nlo_delta_options.rst` for editing and replay.

The resolver marks both derived values as supplied before the include
writer consults the process default card. The native checkpoint omits
the three design inputs and still binds the effective thresholds,
as does IDE 20. The hard-record and audit code therefore sees the
same two cuts as an absolute card. Retain the run card and compiled
include with the per-draw audit. No audit column, grid version,
emission law or explicit-history-sum setting changes.
