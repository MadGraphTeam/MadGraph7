MC@NLO matching options
=======================

The following options apply to NLO process directories. They use the
NLO run and shower cards in ``Cards/``. Leave them at their defaults to
reproduce the original matching choice.

Weak jets in FxFx
-----------------

For all FxFx runs (``ickkw = 3``), the generator applies the physical
``ptj`` requirement to the clustering history. A weak jet may be exempt,
so assigning a minimum transverse momentum of ``ptj`` to each light
parton when computing the minimum partonic energy can remove allowed
events. The joint calculation already included this region.

Generate **fresh grids, unweighting envelopes and hard events** for
all FxFx multiplicities. Real and Born states use the partonic
centre-of-mass frame to choose histories in hadronic collisions.
At a vertex with a coloured parent and one coloured daughter,
the Sudakov scale uses the momenta of those two coloured legs in
the selected diagram, independently of their order in the event.
After recoil, the last two nominally massless jets can balance
in the transverse plane. In that case the beam ranking resolves
the tie by beam direction and then by the scalar sum of the
original transverse momenta. This prevents a vanishingly small
recombination mass from selecting a different history. The selected
distance retains the actual transverse mass. This rule can also
change histories at finite virtuality.

Changing shower settings cannot correct an earlier integration.
Conventional grids require ``IDE 21`` version 5 and joint
``fxfx_delta = True`` grids require ``IDE 19`` version 7.

Use ``deltar_fxfx_match_weak`` in ``Cards/shower_card.dat`` to study the
jet-matching veto in a joint FxFx and MC@NLO-Δ or MC@NLO-Δr run with
PYTHIA 8. These runs use ``ickkw = 3`` and ``fxfx_delta = True`` in the
NLO run card. Ordinary MC@NLO and unmerged showers do not support the
variation.

In some clustering histories a light parton belongs to a weak branch
of the hard process. The LHE file labels this parton separately. The
default (``F``) excludes such partons from the QCD matching subset.
They can still contribute to physical jets. With the following setting
the veto treats them as ordinary light partons instead.

.. code-block:: text

   deltar_fxfx_match_weak = T

Re-shower the same hard events with this choice at **every** Born
multiplicity. For example, in a merged W + 0, 1, 2 jets sample change
all three shower cards together. Use the same merging scale in each
sample. The variation changes which events pass the veto, so recompute
the accepted cross sections as well as the shapes.

This is a diagnostic. It keeps the weak labels in the input file,
the hard-event weights, the clustering used for the hard calculation
and the shower starting scales fixed. It does not implement a new
hard-process merging prescription. A closer agreement of two curves
under this variation alone cannot establish the accuracy of either
prediction.

Sum over shower histories
-------------------------

A real event can come from several shower histories. The parameter
``MCExplicitKLSum`` in ``Cards/FKS_params.dat`` sums the matching terms
over these histories. It is off by default. Keep it off for all
processes, with and without the second jet cut described below.

With ``deltar_mode = 3`` the sum serves as a check of unmerged samples.
Each history keeps its own first emission. Only the complete hard
remainder is summed over the histories and shared among the FKS
labels. Events without a first emission and the total rate do not
change. Two parameters apply only when the sum is on.

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Parameter
     - Meaning
   * - ``hard_law_survival``
     - Reference survival: 0 zero (default), 1 one, 2 analytic. It
       changes the statistical fluctuations, not the prediction.
   * - ``hard_law_start``
     - Continuation of the shared term: 0 native share of the label
       (default), 1 hard start, 2 first-emission start.

An earlier version used the sum in the first emission itself. It moved
rate between different Born configurations and distorted the distance
between the jet and the top quark in :math:`t\bar tj` production. That
law can no longer be selected. A card with ``hard_law = 0`` and the sum
switched on is refused, and so are grids and events made with it.
Regenerate grids after changing any of these parameters.

A second jet cut on hard event records
---------------------------------------

In an unmerged MC@NLO-Δr run with ``deltar_mode = 3`` and at least one
light Born jet, you can apply a second jet cut after combining the
weights for each hard event, before unweighting and showering. For
example, the following NLO run-card settings use an internal threshold
of 20 GeV and retain the records that pass 30 GeV.

.. code-block:: text

   20.0 = ptj
   30.0 = deltar_outer_ptj
      4 = deltar_outer_sample

Mode 3 with ``deltar_outer_sample = 4`` is called Δρ. It is the
recommended DeltaR method for processes with Born jets. Without them
use mode 3 without the second cut.

The defaults of the other ``deltar_`` parameters are not the settings of
the validated Δρ samples. For jets above 20 GeV these used the values
below in ``Cards/run_card.dat``, for all processes.

.. code-block:: text

   pythia8 = parton_shower
   True = mcatnlo_delta
   4, 4, 2 = folding
   5.0 = ptj
   3 = deltar_mode
   2 = deltar_kernel
   2.0 = deltar_pt0
   False = deltar_dipoles
   2 = deltar_ordering
   True = deltar_isr_cover
   True = deltar_isr_restore
   True = deltar_hf_guard
   3 = deltar_evolution
   2 = deltar_isr_shape
   True = deltar_lattice
   True = deltar_label_average
   3 = deltar_isr_control
   10.0 = deltar_outer_ptj
   4 = deltar_outer_sample

They also set ``MCVirtualInS`` and ``MCSumVirtualHelicities`` to
``.true.`` and ``MCOrdinaryEnvelopeFactor`` to ``2.0d0`` in
``Cards/FKS_params.dat``.

With ``deltar_evolution`` above zero the integration reads the cutoffs,
couplings and beam PDFs of the shower. This needs the
`PYTHIA 8 version with the DeltaR hooks
<https://github.com/ValentinHirschi/pythia8/tree/mcatnlo_deltar>`_.
Set the environment variable ``DELTAR_PYTHIA8`` to its directory before
the process is compiled, and use the same installation for the shower.

The usual ``ptj`` cut still regulates the integration. The outer cut
uses the same light flavours, jet algorithm, radius and rapidity
acceptance. For a process with *m* light Born partons it requires
at least *m* jets, also on real records with one additional parton.
The measurement precedes any reassignment of shower masses. A jet
reconstructed from the final file can move across this cut.

Set both outer parameters to zero to disable the feature. A positive
``deltar_outer_ptj`` must be at least as large as a positive ``ptj``.
Choose one of the following values for ``deltar_outer_sample``.

.. list-table::
   :header-rows: 1
   :widths: 16 84

   * - Value
     - Records retained
   * - 0
     - All. When the outer threshold is positive, annotate the real
       records without restricting the generated sample.
   * - 1
     - Real records passing the outer cut.
   * - 2
     - Real records failing the outer cut.
   * - 3
     - All Born records without a resolved first emission.
   * - 4
     - Real and Born records passing the same outer cut.
   * - 5
     - Real and Born records failing that cut.

Use a strictly higher outer threshold for samples 2 and 5. Integrate
each selected sample separately to obtain its own cross section and
unweighting grid. For the inclusive prediction at the internal cut,
add the independently normalised distributions of samples 4 and 5,
or those of 1, 2 and 3. The two decompositions overlap. Do not add
one to the other.

A selected sample on its own defines a different prediction. In
particular, an event failing the hard cut can pass a jet analysis
after showering. Check this migration with the complementary sample
or a fully inclusive control and vary the internal threshold before
drawing conclusions from a smaller negative-weight fraction.

Specifying the two gaps (Δρ)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For unmerged mode 3 with sample 4 or 5, you can derive both cuts from
a declared reference threshold and two independent positive gaps.
Replace the corresponding lines in the NLO run card, for example

.. code-block:: text

   auto = ptj
   auto = deltar_outer_ptj
      4 = deltar_outer_sample
   20.0 = deltar_reference_ptj
   10.0 = deltar_outer_buffer
    5.0 = deltar_inner_buffer

All three inputs are in GeV. Subtract ``deltar_outer_buffer`` from
``deltar_reference_ptj`` to obtain ``deltar_outer_ptj`` (10 GeV).
Subtract ``deltar_inner_buffer`` from that hard-record cut to obtain
``ptj`` (5 GeV). The example illustrates the arithmetic. Validate
both gaps independently for the intended observables. The reference
does not impose a fiducial cut or inspect the analysis.

All three inputs default to zero, leaving the ordinary absolute
settings in force. To enable the calculation, supply all three as
finite positive numbers and require a strictly positive internal
cut. Omit each absolute entry or use ``auto``. Numeric entries,
including those in an exported card, must agree with the result.
The launch writes both resolved thresholds to the card and banner.
To change the gaps on a saved card, reset both cuts to ``auto``.
To return to absolute inputs, zero the three inputs and specify both
cuts numerically. To disable the partition, also set the outer cut
and sample to zero.

The compiled card and restart checks use the effective absolute cuts.
An equivalent absolute card gives the same measurement and grid
identity. Reintegrate when either cut or the selected sample changes.
Launch with compilation enabled when using the gaps. The option is
unavailable for FxFx and fixed-order calculations. For ordinary
generation use the existing ``ptj`` directly.

Outer measurement in the joint FxFx study
-----------------------------------------

Joint FxFx runs support direct W⁺ production with zero to two jets and
stable top pairs with zero or one jet, both with five light flavours.
Set the maximum multiplicity in the shower card to two or one. The
shower clusters light partons radiated by the top quarks together with
the light jets, as the matrix elements do. Ordinary FxFx runs with top
pairs keep PYTHIA's separate treatment of this radiation.

With ``ickkw = 3``, ``fxfx_delta = True`` and ``deltar_mode = 3`` the
NLO run card accepts the absolute ``ptj`` and ``deltar_outer_ptj`` in
GeV. ``MCExplicitKLSum`` must be off in all joint FxFx runs, which is
the default. Use sample 0 for inclusive generation with optional
annotations, 4 to keep passes or 5 to keep failures. Set the three unmerged gap inputs to zero.
The choice of outer cut must be checked against the shower veto for
every merging scale and hard multiplicity.

Each real or projected hard history uses the retained clustering
scales and the exclusive jet resolution of its original FxFx cut,
with the same weak-leg mask. The outer test raises the threshold on
those quantities. It does not impose a new inclusive jet selection
or change the merging scale. The shower still applies its matching
veto. A real state that fails the outer test contributes to sample 5
with its own history. Its weight is never reassigned to a passing
Born state. Add independently normalised complementary samples when
checking the inclusive result. Verify both pre-veto and post-veto
rates and distributions. Reuse an unchanged zero-jet sample only
after verifying identical support, and retain its statistical
correlation between the predictions.
