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

Use ``deltar_fxfx_match_weak`` in ``Cards/shower_card.dat`` to choose the
jet matching of FxFx runs (``ickkw = 3``) with PYTHIA 8.318 or later. It
works for ordinary MC@NLO events and for events generated with
``fxfx_delta = True``. Unmerged events and other showers do not support it.

In some clustering histories a light parton belongs to a weak branch
of the hard process. The LHE file labels this parton separately. The
default (``F``) excludes such partons from the QCD matching subset.
They can still contribute to physical jets. With the following setting
the veto treats them as ordinary light partons instead.

.. code-block:: text

   deltar_fxfx_match_weak = T

For ordinary FxFx events the setting also clusters the light partons
radiated by top quarks with the other light partons. PYTHIA would use
another measure for them. Events generated with ``fxfx_delta = True``
always follow this rule, so that the setting gives all methods the same
jet matching. Without top quarks it makes no difference.

All merged samples of the paper (W⁺ + 0, 1, 2 jets and tt̄ + 0, 1 jet)
were showered with this setting, for MC@NLO, MC@NLO-Δ and MC@NLO-ρ. To
repeat them, set it to ``T`` in the shower card of every multiplicity and
method.

Re-shower the same hard events with this choice at **every** Born
multiplicity. For example, in a merged W + 0, 1, 2 jets sample change
all three shower cards together. Use the same merging scale in each
sample. The variation changes which events pass the veto, so recompute
the accepted cross sections as well as the shapes.

The setting changes the veto only. The weak labels in the event file, the
weights of the events, the clustering in the hard calculation and the
starting scales of the shower stay the same.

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

The matched first emission then follows the coupling and the PDF evolution
of the shower, but its normalisation contains the parton densities of the
hard process. ``deltar_shower_pdf = 2`` uses the density ratio of the
shower at the emission scale instead, exactly as in the shower. ``1`` does
so on the emitting leg only, ``0`` (default) not at all. NLO accuracy and
the total rate are the same. If the PDF sets of hard process and shower
differ, spectra at low transverse momentum change by the ratio of the two
sets, as in MC@NLO. The setting needs ``deltar_evolution`` 2 or 3 and an
unmerged sample.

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

True weights for events above the bound
---------------------------------------

The event generation of an NLO or LO run with parton shower accepts a
point with probability *f/b*, where *f* is the size of its weight and
*b* the bound of its phase-space cell from the integration. In a few
cells the bound is too small. Such an event is accepted, but the part
of its weight above the bound is lost when all events get the same
size of weight. With the following line in ``Cards/run_card.dat`` these
events keep their true weight.

.. code-block:: text

   True = keep_overweight

The default is ``False``. The setting acts on the generation and on the
collection of the events. The grids and the executables do not depend on
it: ``launch --only_generation`` accepts finished grids after a change
of the setting. This holds for grids from an executable that knows the
setting. Older grids need a new integration, with a new output of the
process.

* The random numbers and the events are the same with and without the
  setting. Only the weights differ.
* Each event has the factor *c* = max(1, *f/b*), divided by the mean of
  *c* over all events of its integration channel. The separate virtual
  contribution has its own bound and its own mean. The number of events
  and the sum of \|weight\| of each channel therefore stay the same. All
  other events of a channel with such an event become a little lighter.
  With ``event_norm = bias`` the weights already differ. Then the sum of
  the factors is kept, but not the sum of \|weight\|.
* The mean comes from the events themselves. In a channel with only a few
  events it follows a large factor, and less of the weight above the
  bound is restored. An event that is alone in its channel has the factor
  one. The lost part of the excess is about *c/n* for *n* events in the
  channel. It is the same in every run, so an average over many small
  runs does not remove it. Generate more events in one run instead, or
  use one common mean of *c* for all runs from the same grids.
* The signed event weights then add up to the integrated cross section
  within the statistical errors, also when many events lie above the
  bound. The cross section in the summary comes from the integration
  and does not change.
* Scale and PDF weights in the event file follow the weight of their
  event.
* The summary of the run gives the number of events above the bound,
  the part of the sum of \|weight\| that is restored, and the largest
  factor.

Few events with a large factor increase the statistical fluctuations.
Raise ``MCOrdinaryEnvelopeFactor`` (or ``MCVirtualEnvelopeFactor`` for
the separate virtual contribution) in ``Cards/FKS_params.dat`` to get
fewer of them, at the price of a longer generation. The two settings
can be combined.

The events no longer have the same \|weight\|. The file therefore uses
the weighting strategy ``-4`` of the Les Houches format (``IDWTUP``) for
every ``event_norm``, with ``-1`` as the maximum weight (``XMAXUP``), as for
``event_norm = bias``. Every analysis must use the weight of each event.
The interfaces to PYTHIA 6 and 8, HERWIG 6 and Herwig 7, MadSpin and the
reweighting tools do so. For HERWIG 6 and Herwig 7 this was checked by
reading the code only. An analysis that only counts events, or that uses
only the sign of the weight, does not. This includes the numbers of
negative events of the scripts in ``tests/validation/deltar``. With ``event_norm = sum`` or
``unity`` the mean weight is not the cross section, although ``-4`` says
so, and the run gives a warning. Use ``average`` (the default) if a
program takes the cross section from the mean weight.

The files of a run must agree with the card. After a change of the
setting generate the events again. A mixture is refused. Fixed-order
runs ignore the setting.
