MC@NLO-ρ and other matching options
===================================

NLO events for PYTHIA 8 can be generated with three matching methods.

.. list-table::
   :header-rows: 1
   :widths: 24 40 36

   * - Method
     - Run card
     - First emission
   * - MC@NLO
     - ``False = mcatnlo_delta``
     - from the shower
   * - MC@NLO-Δ (`arXiv:2002.12716 <https://arxiv.org/abs/2002.12716>`_)
     - ``True = mcatnlo_delta``
     - from the shower, below one scale for each dipole
   * - MC@NLO-ρ (`arXiv:2612.46139 <https://arxiv.org/abs/2612.46139>`_)
     - ``True = mcatnlo_delta``, ``3 = deltar_mode``
     - generated together with the hard process

In MC@NLO-ρ the shower continues below the scale of the first emission.
The method reduces the number of events with a negative weight. The total
rate and the NLO accuracy are those of MC@NLO.

This page describes the settings of MC@NLO-ρ, the merging of the three
methods, and some options for all of them. The settings belong to the
cards in ``Cards/`` of an NLO process directory: ``run_card.dat``,
``FKS_params.dat`` and ``shower_card.dat``. The methods and options are off
by default. The comments in the cards explain every single value. The
settings ``deltar_…`` appear in ``run_card.dat`` after ``update deltar`` or
``set deltar_mode 3`` at the prompt for the cards. You can also add
their lines by hand.

Running MC@NLO-ρ
----------------

MC@NLO-ρ reads the coupling, the parton densities and the thresholds of
the first emission from the shower. This needs `PYTHIA 8.318 with the
hooks for MC@NLO-ρ
<https://github.com/ValentinHirschi/pythia8/tree/mcatnlo_deltar>`_.

.. code-block:: bash

   git clone -b mcatnlo_deltar https://github.com/ValentinHirschi/pythia8
   cd pythia8 && ./configure && make

Then set ``pythia8_path`` to this directory at the MadGraph7 prompt, and
keep it with ``save options pythia8_path``. The generation and the shower
both use it. The environment variable ``DELTAR_PYTHIA8`` selects another
installation for the generation. Add ``--with-lhapdf6=DIR`` to
``./configure`` if the shower must use the parton densities of the hard
process (see below).

The shower also needs HepMC, unless ``shower_card.dat`` names an analysis
(``ANALYSE``). Type ``install hepmc3`` at the MadGraph7 prompt before you
output the process. Without HepMC the run stops at the shower, after the
generation of the events.

Generate and output the process as usual, for example

.. code-block:: text

   import model loop_sm-no_b_mass
   define p = g u d s c b u~ d~ s~ c~ b~
   define j = p
   generate p p > t t~ [QCD]
   output

Then change the following lines of the cards. ``deltar_mode = 3`` alone is
not enough, because the defaults of the other settings are not the
recommended values. A warning lists the settings that differ from them.

.. code-block:: text
   :caption: Cards/run_card.dat

   nn23nlo = pdlabel
   PYTHIA8 = parton_shower
   True    = mcatnlo_delta
   3       = deltar_mode
   4,4,2   = folding
   2       = deltar_kernel
   2.0     = deltar_pt0
   False   = deltar_dipoles
   2       = deltar_ordering
   True    = deltar_isr_cover
   True    = deltar_isr_restore
   2       = deltar_isr_shape
   True    = deltar_hf_guard
   3       = deltar_evolution
   True    = deltar_lattice
   True    = deltar_label_average
   3       = deltar_isr_control
   False   = reweight_scale
   False   = reweight_pdf
   False   = store_rwgt_info
   none    = systematics_program

.. code-block:: text
   :caption: Cards/FKS_params.dat

   #MCVirtualInS
   .true.
   #MCSumVirtualHelicities
   .true.
   #MCOrdinaryEnvelopeFactor
   2.0d0

.. code-block:: text
   :caption: Cards/shower_card.dat

   pdfcode = 0

Edit ``FKS_params.dat`` in a text editor, since ``set`` does not change it.
For processes with light jets at the Born level, and only for them, set
also the two jet cuts of the next section.

The method works for QCD corrections, two proton beams and PYTHIA 8. Only
the central weight is available: no scale and PDF variations and no
biased events. A card that does not fulfil a condition is refused, and the
message names the setting to change.

``launch --only_generation`` generates more events with a finished
integration. Keep ``0 = iseed`` in ``run_card.dat`` for this, from the first
run on. Each run then takes new random numbers, and you can add the samples.
If the first run used your own ``iseed``, MadGraph7 sets it back to 0 in the
card afterwards. ``--only_generation`` then accepts only the same number again,
and many events are the same as in the first run. Do not add these two samples.
For an independent sample start a complete run with another ``iseed``.

Parton densities
----------------

The hard process, the first emission and the shower can use different
parton densities. Two combinations are consistent:

.. list-table::
   :header-rows: 1
   :widths: 40 20 14 26

   * - First emission and shower
     - ``deltar_evolution``
     - ``pdfcode``
     - LHAPDF
   * - the internal set of PYTHIA (NNPDF2.3 LO)
     - 3
     - 0
     - not needed
   * - the set of the hard process
     - 1
     - 1 (default)
     - needed by MadGraph7 and PYTHIA

``pdfcode`` is a setting of the shower card. ``deltar_evolution = 1`` takes
only the coupling from PYTHIA. For the second line install LHAPDF, set
``lhapdf`` in MadGraph7 and configure PYTHIA with ``--with-lhapdf6``. This
is also necessary for a built-in set of MadGraph7 like ``nn23nlo``.
Other combinations give a warning or an error before the shower.

The rate of the first emission follows the evolution of the parton
densities in the shower, but its normalisation contains the densities of
the hard process. With ``deltar_shower_pdf = 2`` it uses the ratio of the
shower densities at the scale of the emission instead, exactly as the
shower does. With ``1`` this applies only to the parton that emits. The
total rate and the NLO accuracy are the same. If the hard process and the
shower use different densities, spectra at low transverse momentum change
by the ratio of the two sets, as in MC@NLO. The setting needs
``deltar_evolution`` 2 or 3 and no merging.

Processes with jets
-------------------

For *m* > 0 light partons at the Born level, MC@NLO-ρ uses two jet cuts.
The usual cut ``ptj`` regulates the integration. The second cut,
``deltar_outer_ptj``, acts on the final events, after the weights of an
event are combined and before the unweighting. An event passes if it has at
least *m* jets above the cut, where the real emission counts as a parton.
Both cuts use the same jet algorithm, radius and rapidity range.

.. code-block:: text

    5.0 = ptj
   10.0 = deltar_outer_ptj
      4 = deltar_outer_sample

These values are suitable for jets above 20 GeV in the analysis. For
dijets above 75 GeV use 40 GeV and 50 GeV. The cuts must be well
below the threshold of the analysis, because the shower moves events
across the cut. Check other choices by varying both cuts. Without light
partons at the Born level, for example for W⁺ or top-pair production, do
not use the two ``deltar_outer`` settings. They stay at zero.

``deltar_outer_sample`` selects the events to generate.

.. list-table::
   :header-rows: 1
   :widths: 16 84

   * - Value
     - Events
   * - 0
     - all, without a second cut on them
   * - 1
     - with a real emission, above the cut
   * - 2
     - with a real emission, below the cut
   * - 3
     - without a real emission
   * - 4
     - all events above the cut
   * - 5
     - all events below the cut

The sum of the samples 4 and 5 is the complete result for the cut ``ptj``,
and so is the sum of 1, 2 and 3. Integrate each sample separately. The
samples 2 and 5 need ``deltar_outer_ptj`` larger than ``ptj``. Sample 5
shows how many events below the cut pass the analysis after the shower.

Instead of the two cuts you can give the threshold of the analysis and two
distances. In this example the cuts are again 10 GeV and 5 GeV.

.. code-block:: text

   auto = ptj
   auto = deltar_outer_ptj
      4 = deltar_outer_sample
   20.0 = deltar_reference_ptj
   10.0 = deltar_outer_buffer
    5.0 = deltar_inner_buffer

The cut on the events is ``deltar_reference_ptj`` minus
``deltar_outer_buffer``, and ``ptj`` is this cut minus
``deltar_inner_buffer``. The run writes the two resulting cuts to the card.
To change the distances later, set both cuts to ``auto`` again. The three
values are zero by default, which means that they are not used.

Start of the shower in the hard remainder
-----------------------------------------

There are three kinds of MC@NLO-ρ events: without an emission, with a first
emission, and the hard remainder, which contains the rest of the real
emission. An event of the hard remainder has the scale of the real emission in
its FKS sector. If the Born process has light partons, one of them can be
softer than this emission. A shower that starts at this scale can then add
partons that are harder than a parton of the event. The setting
``deltar_shower_start`` selects the start of the shower for these events.

.. list-table::
   :header-rows: 1
   :widths: 16 84

   * - Value
     - Start of the shower
   * - 1 (default)
     - the smaller of the scale of the emission and *µ*, but at least
       ``deltar_qcut``
   * - 0
     - the scale of the emission, as in the paper

Here *µ* is the smallest transverse momentum of the light partons in the
final state, with respect to the beams and to each other. It is the minimum
of all *pT(i)* and of all min(*pT(i)*, *pT(j)*) ΔR(*i*, *j*), where ΔR
contains the difference in rapidity. Light partons are gluons and quarks up
to ``maxjetflavor``. Heavier quarks do not count. P. Nason and C. Oleari use a
similar scale for POWHEG events (`arXiv:1303.3922
<https://arxiv.org/abs/1303.3922>`_, section 4).

The setting changes only the starting scales in the event file. The momenta,
the colours and the weights of the events stay the same, and so do the other
two kinds of events. Without light partons at the Born level both values give
the same events. After a change integrate and generate the events again.

For W⁺jj and Zjj the rate for two jets above 20 GeV is lower with 1 than with
0, by 4.24 ± 0.06 % and 4.12 ± 0.11 %. The setting also acts with the sum over
shower histories and with FxFx merging. There the merged rate at 30 GeV is
higher with 1, by 0.27 ± 0.04 % for W⁺ with up to 2 jets and by 1.29 ± 0.07 %
for tt̄ with up to 1 jet: the shower gives fewer jets, so that more events pass
the matching.

FxFx merging
------------

FxFx merging (``ickkw = 3``) is available with all three methods. For
MC@NLO-Δ and MC@NLO-ρ set these lines of ``run_card.dat``. The entry
``fxfx_delta`` is not in the default card.

.. code-block:: text

   3    = ickkw
   True = fxfx_delta
   1.0  = jetradius

Both methods also need the lines of ``FKS_params.dat`` above, that is,
``MCVirtualInS`` and ``MCSumVirtualHelicities``.

It supports the production of a W⁺ boson with 0, 1 and 2 jets and of
stable top pairs with 0 and 1 jet, with five light flavours. It is
available for the settings of the example above with
``deltar_evolution = 1`` or ``3`` and both values of ``deltar_shower_start``
(MC@NLO-ρ) or with ``2,2,1 = folding`` and ``0 = deltar_mode`` (MC@NLO-Δ), for
beams of 6500 GeV, ``pdlabel = nn23nlo``, and the default scales. ``ptj`` must not
be larger than 10 GeV and must be below the merging scale. For MC@NLO-ρ
with jets use ``5.0 = ptj``, ``10.0 = deltar_outer_ptj`` and
``4 = deltar_outer_sample``. Here the second cut acts on the clustering
scales of FxFx.

In the shower card, set ``Qcut`` to the merging scale and ``njmax`` to the
largest number of Born jets (2 for W⁺, 1 for top pairs). Without these two
values the run is refused, with ``launch -f`` only at the shower step. Use
``pdfcode = 1`` for MC@NLO-Δ and for MC@NLO-ρ with ``deltar_evolution = 1``,
as in the paper. This needs LHAPDF in MadGraph7 and PYTHIA (see above). With
``deltar_evolution = 3`` use ``pdfcode = 0``.

Generate every multiplicity in its own process directory. Shower them all
with the same values, and add the results.

Partons from weak clusterings
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In some clustering histories a light parton is part of a weak splitting,
for example a quark next to the W boson. The event file marks this parton.
By default PYTHIA leaves such partons out of the matching of partons and
jets. The following line in ``shower_card.dat`` treats them like all other
light partons.

.. code-block:: text

   deltar_fxfx_match_weak = T

The setting is available for ordinary MC@NLO, MC@NLO-Δ and MC@NLO-ρ
events, with FxFx merging and PYTHIA 8.318 or later. For ordinary MC@NLO
events it also clusters the light partons that top quarks radiate with the
other light partons. PYTHIA would use another measure for them. Events
generated with ``fxfx_delta`` always follow this rule. With the setting,
the jet matching is therefore the same for all methods.

All merged samples of the paper (W⁺ with 0, 1 and 2 jets, top pairs with 0
and 1 jet) were showered with this setting, for all three methods. To
repeat them, use it for every multiplicity and method.

The setting changes which events pass the matching. It does not change the
events, their weights or the starting scales of the shower. The hard events
can be showered again with the other choice, always for all multiplicities
together.

Settings of the paper
---------------------

The samples of the paper (S. Frixione and V. Hirschi, `arXiv:2612.46139
<https://arxiv.org/abs/2612.46139>`_) use the settings above and those of this
section, for proton beams at 13 TeV. The
`cards of all samples
<https://mcatnlo-rho.pages.dev/papers/MCatNLO-rho-cards.tar.gz>`_ are public.

MC@NLO-Δ and MC@NLO use the same process definitions, parton densities and
``pdfcode``. MC@NLO-Δ also uses the three lines of ``FKS_params.dat`` above, and
so does MC@NLO without merging. With ``MCVirtualInS`` or
``MCSumVirtualHelicities`` only the central weight is available, so set also
``False = reweight_scale``, ``False = reweight_pdf`` and
``False = store_rwgt_info``.

.. code-block:: text

   0 = deltar_shower_start

All MC@NLO-ρ samples of the paper use this line. MadGraph7 then prints a
warning that recommends the value 1. Ignore it to repeat the paper. The
default 1 gives other results than the paper only for processes with light
partons at the Born level. Some figures of the paper also show the effect of
the value 1, as lines named "ρ (lowered shower-scale)".

The paper also shows two variants of MC@NLO-ρ without merging, one with
``1,1,1 = folding`` and one with ``2,2,1 = folding``. Both have
``False = deltar_lattice``, ``False = deltar_label_average``,
``0 = deltar_isr_control`` and no second jet cut (``0 = deltar_outer_ptj`` and
``0 = deltar_outer_sample``). MC@NLO-Δ is shown with the same two foldings, and
merged only with ``2,2,1``.

In all samples events above the maximum weight keep their true weight
(``True = keep_overweight`` in ``run_card.dat``, see the last section). The
showers have no hadronisation and no QED radiation, and top quarks and bosons
are stable:

.. code-block:: text
   :caption: Cards/shower_card.dat

   hadronize  = F
   qed_shower = F
   wp_stable  = T
   wm_stable  = T
   z_stable   = T
   h_stable   = T
   pythia8_options = {'HadronLevel:all': 'off', '6:mayDecay': 'off'}

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Processes
     - Model and parton densities
   * - Higgs production in gluon fusion
     - the public UFO model ``HC_NLO_X0_UFO-heft`` with the same ``p`` and
       ``j`` and ``nn23nlo``
   * - bb̄, bb̄Z, W⁺W⁻, W⁺W⁻Z, W⁺W⁻j
     - ``import model loop_sm``, ``p`` and ``j`` without b quarks,
       ``4 = maxjetflavor``, ``lhapdf = pdlabel``, ``334700 = lhaid``
   * - all others
     - ``import model loop_sm-no_b_mass``, five flavours in ``p`` and ``j``
       as above, ``nn23nlo = pdlabel``

``nn23nlo`` is the built-in set NNPDF2.3 NLO with QED and αs(mZ) = 0.119, number
247200 of LHAPDF. The set 334700 is NNPDF4.0 NLO with four flavours.

Higgs production with 0, 1 and 2 jets and dijets have additional coupling
orders. For all other processes ``[QCD]`` after the particles is enough, as in
the example above.

.. code-block:: text

   generate p p > x0 / t a QNP=1 [QCD]
   generate p p > x0 j / t a QCD=3 QED=0 QNP=1 [QCD]
   generate p p > x0 j j / t a QCD=4 QED=0 QNP=1 [QCD]
   generate p p > j j QCD=2 QED=0 [QCD]

.. list-table::
   :header-rows: 1
   :widths: 34 12 18 14 12 10

   * - Samples
     - ``ptj``
     - ``deltar_outer_ptj``
     - ``deltar_outer_sample``
     - ``deltar_evolution``
     - ``pdfcode``
   * - no light parton at the Born level
     - not used
     - 0
     - 0
     - 3
     - 0
   * - light partons at the Born level, except dijets
     - 5
     - 10
     - 4
     - 3
     - 0
   * - dijets
     - 40
     - 50
     - 4
     - 1
     - 1
   * - FxFx merging, no jet
     - 10
     - 0
     - 0
     - 1
     - 1
   * - FxFx merging, with jets
     - 5
     - 10
     - 4
     - 1
     - 1

The columns ``deltar_`` apply to MC@NLO-ρ only. In the public cards ``pdfcode``
is 247200 instead of 1, which is the same set. The merged samples of MC@NLO-Δ
and MC@NLO use ``10.0 = ptj`` for every multiplicity. MC@NLO events have no
folding. For merged MC@NLO samples, and only for them, ``MCVirtualInS`` and
``MCSumVirtualHelicities`` are off, because they are not available there. Some
merged samples use a larger ``MCOrdinaryEnvelopeFactor``, up to 32, and merged
W⁺ + 2 jets with MC@NLO also 16 for ``MCVirtualEnvelopeFactor``. These factors
change only the generation time and the number of events above the maximum
weight.

The MC@NLO-ρ samples of ZZ, W⁺W⁻, ZZZ, W⁺W⁻Z and tt̄Z were produced with a
corrected reference scale for the shower. With this version the rates and the
fractions of negative weights agree with the paper. The spectrum of the
transverse momentum of the bosons together can differ by 3 to 4 % between 30
and 100 GeV, that of tt̄Z by about 6 % between 100 and 200 GeV.

The showers with ``pdfcode = 1`` for dijets and for merged samples use three
more settings of the PYTHIA version above, for all methods. The first one
takes the light parton densities at a scale of at least 2 GeV. The other two
increase the number of trial emissions, because some acceptance weights are
larger than one otherwise. For these samples use this line instead of the
shorter one above:

.. code-block:: text

   pythia8_options = {'HadronLevel:all': 'off', '6:mayDecay': 'off', 'SpaceShower:lightPDFScaleMin': '2', 'SpaceShower:QCDtrialFactor': '8', 'SpaceShower:thresholdTrialFactor': '8'}

Sum over shower histories
-------------------------

A real emission can come from several shower histories. The parameter
``MCExplicitKLSum`` in ``FKS_params.dat`` sums the MC@NLO subtraction terms
over these histories for each event. It is off by default. Keep it off
for all processes.

With MC@NLO-ρ the sum is a check of the method, without merging. Only the
hard remainder is summed over the histories and shared among the FKS
sectors. The first emission of each history, the events without an emission
and the total rate do not change. Two more parameters control this sum:

* ``hard_law_survival`` is the reference for the survival probability: 0 for
  zero, 1 for one, 2 for an analytic estimate. It changes the statistical
  fluctuations and not the mean.
* ``hard_law_start`` is the starting scale of the shower for these events:
  0 for that of the FKS sector, 1 for the hard scale, 2 for the scale of the
  first emission.

``deltar_shower_start = 1`` lowers only the start of events from the hard
remainder, not the scale of a first emission. For ``hard_law_start = 1`` these
are all shared events, for 0 a part of them, and for 2 only those without a
first emission.

Repeat the integration after a change of these parameters.

Options for MC@NLO-Δ
--------------------

These options reduce the fluctuations of the weights in MC@NLO-Δ events. They
are off by default, and the samples of the paper do not use them. They are not
available with merging. The options of ``FKS_params.dat`` also need the
conditions of ``MCVirtualInS``.

* ``MCSFoldCopies`` averages two or four sets of radiation folds for one S
  event.
* ``MCGroupHistoryRows``, ``MCSumHistoryFlows`` and ``MCHistoryScaleFolds``
  belong to the sum over shower histories. The first one combines H events
  with the same particles, the second one sums over the Born colour flow in
  each history, and the third one averages over the starting scale of the
  shower.
* ``delta_scalar_h`` in ``run_card.dat`` gives H events the single starting
  scale of MC@NLO instead of one scale for each dipole.

True weights for events above the maximum weight
------------------------------------------------

The generator accepts a point with the probability *f/b*, where *f* is the
size of its weight and *b* the maximum weight that the integration found
for this region. For a few points *f* is larger than *b*. All events get the
same size of weight, so that the part above the maximum is lost. With the
following line in ``run_card.dat`` these events keep their true weight. It
works for NLO and LO runs with a parton shower and for all methods.

.. code-block:: text

   True = keep_overweight

* The events are the same with and without the setting. Only their weights
  differ.
* Each event gets the factor *c* = max(1, *f/b*), divided by the mean of *c*
  over all events of its integration channel. Virtual events that are
  generated separately have their own mean. The number of events and the
  sum of \|weight\| of each channel stay the same, and all other events of a
  channel become a little lighter. For ``event_norm = bias``, the sum of the
  factors stays the same instead.
* The sum of the event weights agrees with the integrated cross section
  within the statistical errors, also with many events above the maximum.
  The cross section in the summary comes from the integration and does not
  change.
* Scale and PDF weights follow the weight of their event.
* The summary of the run gives the number of events above the maximum, the
  part of the sum of \|weight\| that is restored, and the largest factor.
* The mean comes from the events themselves. In a channel with *n* events, a
  part of about *c/n* of the excess is still missing. An average over many
  small runs does not remove it, more events in one run do.

A few events with a large factor increase the statistical fluctuations. A
larger ``MCOrdinaryEnvelopeFactor`` in ``FKS_params.dat`` (or
``MCVirtualEnvelopeFactor`` for separate virtual events) makes them rare,
at the price of a longer generation. The two settings can be combined.

The setting acts on the generation and the collection of the events. It
does not change the integration, so ``launch --only_generation`` can use
finished grids. Generate all events of a run again after a change: a
mixture is refused. Fixed-order runs ignore the setting.

The events have different weights, which every analysis must use. The file
has the weighting strategy ``-4`` of the Les Houches format (``IDWTUP``), as
for ``event_norm = bias``. The interfaces to PYTHIA, HERWIG and Herwig,
MadSpin and the reweighting tools read the weights. With
``event_norm = sum`` or ``unity`` the mean weight is not the cross
section, contrary to the meaning of ``-4``, and the run gives a warning. Use
``average`` (the default) if a program takes the cross section from the mean
weight.
