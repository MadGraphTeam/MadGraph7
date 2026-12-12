Coming from MadEvent
====================

MadEvent is configured with ``Cards/run_card.dat``, a list of ``value = name`` lines. MG7 uses
``Cards/run_card.toml`` instead, which is described in :doc:`run_card`. This page shows where
the MadEvent settings went. The ``param_card.dat`` is unchanged.

Not every MadEvent setting has a counterpart yet. The last section lists what is missing.

Setting values from old scripts
-------------------------------

At the launch question, a few MadEvent names are translated to their MG7 equivalent, so
existing scripts keep working. These are ``nevents``, ``gridpack``, ``fixed_ren_scale``,
``scale``, ``dsqrt_q2fact1``, ``dsqrt_q2fact2``, ``scalefact``, ``bwcutoff``, ``cut_decays``
and ``use_syst``. The shortcuts ``set lhc``, ``set lep``, ``set fixed_scale``,
``set no_parton_cut`` and ``set dynamical_scale_choice HT/n`` work as before, and so does
``set iseed``. The beam settings ``ebeam``, ``ebeam1``, ``ebeam2``, ``lpp``, ``lpp1``,
``lpp2``, ``pdlabel``, ``pdlabel1``, ``pdlabel2`` and ``lhaid`` are translated as in the
table below, and so are the EVA settings ``polbeam1``, ``polbeam2``, ``ievo_eva``,
``evaorder`` and ``eva_xcut``. MadEvent draws a random seed for ``iseed = 0``. MG7 does the same for
``seed = -1`` and treats ``0`` as an ordinary fixed seed, so ``set iseed 0`` is translated.

The cut names of the `Cuts`_ table are translated as well, so ``set mmll 200`` sets
``lepton-sfos_pair_mass.min`` and ``set ptj1min 50`` sets ``jet_1-pt.min``. As in
``run_card.dat``, a minimum of zero or a negative maximum removes that bound. A cut on the
``parton`` or ``alllepton`` group also adds the group to ``[multiparticles]`` if it is not
there yet. The per-pdg cuts are written as in ``run_card.dat``, for example
``set pt_min_pdg {6: 100}``, and put on a group ``pdg6 = [6, -6]``. ``ptheavy`` is not
translated, because it needs a group of your own.

``fixed_fac_scale``, ``fixed_fac_scale1``, ``fixed_fac_scale2`` and ``maxjetflavor`` are
translated as in the tables below, and so are the numbers of ``dynamical_scale_choice``
(``set dynamical_scale_choice 3``) and ``sde_strategy``. MG7 has one
``scale.fixed_fact_scale`` for both beams, so different ``fixed_fac_scale1`` and
``fixed_fac_scale2`` are reported once the launch question closes.

All other settings must use their new names.

Beams and PDFs
--------------

.. list-table::
    :header-rows: 1
    :widths: 30 30 40

    * - ``run_card.dat``
      - ``run_card.toml``
      - Notes
    * - ``ebeam1``, ``ebeam2``
      - ``beam.ebeam1``, ``beam.ebeam2``
      - One energy per beam. With different energies the events are written, and the
        :math:`\eta` cuts applied, in the lab frame.
    * - ``lpp1``, ``lpp2``
      - ``beam.leptonic``
      - ``false`` for proton beams and ``true`` for lepton beams without PDFs. Antiprotons are
        not supported. Elastic photons (``lpp = 2``) only come from a gamma-UPC ``pdlabel``, set
        as ``beam.upc_flux``.
    * - ``pdlabel``, ``lhaid``
      - ``beam.pdf1``, ``beam.pdf2``
      - The name of the LHAPDF set instead of its id. For example, ``lhaid = 331900`` becomes
        ``"NNPDF40_lo_as_01180"``. ``set beam.pdf`` sets both beams.
    * - ``pdlabel1``, ``pdlabel2``
      - ``beam.pdf1``, ``beam.pdf2``
      - One set per beam. A beam without PDF exists only for a lepton collider, as
        ``beam.leptonic``.
    * - ``pdlabel = eva``, ``lpp1``, ``lpp2`` = ±3, ±4
      - ``beam.eva``, ``beam.lepton1``, ``beam.lepton2``
      - The W, Z and photons of two electron or muon beams (Effective Vector boson
        Approximation), on both beams only. ``beam.leptonic`` stays ``true`` (no PDF set,
        :math:`\alpha_s` from the param card), but the momentum fractions are sampled. The
        density of each incoming vector boson is taken for the helicity its matrix element
        picks, and the W and Z are put on their mass shell, as MadEvent does. A process
        with a W or Z on both beams, such as ``w+ w- > t t~``, gets these beams by default:
        e+ e- at 2 × 15 TeV with a fixed factorization scale.
    * - ``polbeam1``, ``polbeam2``
      - ``beam.polarization1``, ``beam.polarization2``
      - The polarization of the beam leptons of an EVA run, from -100 (left-handed) to 100
        (right-handed). MG7 has no other beam polarization.
    * - ``evaorder``, ``ievo_eva``, ``eva_xcut``
      - ``beam.eva_order``, ``beam.eva_evolution``, ``beam.eva_xcut``
      - The EVA densities at leading log (0), leading power (1) or next-to-leading power
        (2); evolved in ``"q2"`` or ``"pt"`` (``ievo_eva = 1``); with or without the
        :math:`x > M_V / E_\text{beam}` restriction.

Scales
------

.. list-table::
    :header-rows: 1
    :widths: 30 30 40

    * - ``run_card.dat``
      - ``run_card.toml``
      - Notes
    * - ``fixed_ren_scale``
      - ``scale.fixed_ren_scale``
      -
    * - ``fixed_fac_scale``
      - ``scale.fixed_fact_scale``
      - A single switch for both beams.
    * - ``scale``
      - ``scale.ren_scale``
      -
    * - ``dsqrt_q2fact1``, ``dsqrt_q2fact2``
      - ``scale.fact_scale1``, ``scale.fact_scale2``
      -
    * - ``dynamical_scale_choice``
      - ``scale.dynamical_scale_choice``
      - A name instead of a number. ``1`` is ``"transverse_energy"``, ``2`` is
        ``"transverse_mass"``, ``3`` is ``"half_transverse_mass"`` and ``4`` is
        ``"partonic_energy"``.
    * - ``scalefact``
      - ``scale.scale_factor``
      - Applies to the dynamical scale only.

The MadEvent default ``dynamical_scale_choice = -1`` follows the clustering of the diagram,
as needed for MLM merging. In MG7 this is the choice ``"mlm"``, see `MLM merging`_. A card
with a ``ktdurham`` or ``ptlund`` cut is translated to MG7's ``"ckkwl"`` clustering scale
instead. Otherwise the MG7 default is ``half_transverse_mass``.

Generation and phase space
--------------------------

.. list-table::
    :header-rows: 1
    :widths: 30 30 40

    * - ``run_card.dat``
      - ``run_card.toml``
      - Notes
    * - ``nevents``
      - ``generation.events``
      -
    * - ``iseed``
      - ``run.seed``
      - ``-1`` instead of ``0`` for a random seed.
    * - ``run_tag``
      - ``output.run_name``
      - Similar, but the run directory is ``Events/<run_name>_NN``.
    * - ``gridpack``
      - ``gridpack.save_gridpack``
      - See ``[gridpack]`` for further options.
    * - ``bwcutoff``
      - ``cuts.bw_cutoff``
      -
    * - ``cut_decays``
      - ``cuts.cut_decays``
      - ``false`` by default in both.
    * - ``SDE_strategy``
      - ``phasespace.sde_strategy``
      - ``1`` is ``"diagrams"`` and ``2`` is ``"denominators"``.
    * - ``maxjetflavor``
      - ``[multiparticles]`` ``jet``
      - List the PDG ids of the quarks that count as jets. The default includes the quarks
        up to the charm quark and the gluon. Add ``5`` and ``-5`` for ``maxjetflavor = 5``.
    * - ``use_syst``
      - ``systematics.enable``
      - The scale and PDF variations are computed natively. Choose them with
        ``systematics.mur``, ``muf`` and ``pdf``.
    * - ``time_of_flight``
      - ``output.time_of_flight``
      -

Technical settings for the MadEvent run engine, such as ``vector_size``, ``nb_warp``,
``job_strategy``, ``survey_splitting``, ``refine_evt_by_job`` and the ``hel_*`` options, have
no counterpart. The integration and the hardware are configured in ``[run]``,
``[generation]``, ``[vegas]``, ``[phasespace]`` and ``[madnis]`` instead.

MLM merging
-----------

As MadEvent, MG7 sets up MLM merging by itself when the process has several jet
multiplicities (for example ``p p > w+`` with ``add process p p > w+ j``): the scale choice
``"mlm"``, a merging cut ``xqcut = 30`` GeV and no jet ``delta_r`` cuts. The shower then does
the jet matching (``ickkw = 1``, ``JetMatching:qCut = max(xqcut + 20 GeV, 1.5 xqcut)``, and
``JetMatching:coneRadius`` equal to ``merging.jet_radius``). It is not set up for an output
with ``[amplicol]`` subprocesses.

MG7 has two ways of clustering the events back, set by hidden options of the run card. Both
are turned on, with a merging cut of 30 GeV if ``xqcut`` is 0, by typing ``set mlm mg7`` or
``set mlm madevent`` in the launch question.

* ``set mlm mg7``, the default: FxFx's scales and measure (``scale_scheme =
  "clustering_mean"``, ``clustering_measure = "fxfx"``), reclustered as MadEvent does along a
  diagram drawn from its propagators (``clustering_history = "madevent"``,
  ``clustering_diagram_weight = "propagator"``). It needs one evaluation of the matrix
  element per event and is the same for Feynman-diagram and ``[amplicol]`` matrix elements.
* ``set mlm madevent``: MadEvent's choices. ``scale_scheme``, ``clustering_measure`` and
  ``clustering_history`` are ``"madevent"``, the diagram is drawn from :math:`|A_i|^2`
  (``clustering_diagram_weight = "auto"``), ``min_scale`` is MadEvent's 2 GeV floor, and
  ``jet_scale_scheme``, ``parton_line_scheme``, ``alphas_reweighting`` and
  ``pdf_reweighting`` have the values the two codes share. ``jet_radius``, ``max_jet_flavor``
  and ``mlm_shower_start`` are left as they are, since MadEvent has them as run card
  parameters too (``d``, ``maxjetflavor`` and ``mlm_shower_start``). A MadEvent run card with
  ``ickkw = 1`` is converted the same way.

The two modes differ in the scales: the geometric mean of the clustering scales for
``mg7``, MadEvent's scales along the parton lines of each beam for ``madevent``.

MadEvent clusters each event over all diagrams, but reclusters along the diagram of the
event's integration channel when that one calls a different number of partons jets (for
``q g > w q``, the s-channel diagram makes the quark part of the hard process, which the
shower then leaves out of the matching). ``clustering_history = "madevent"`` does the same
with a diagram drawn per event, in one of two ways set by the hidden
``beam.clustering_diagram_weight``:

* ``"amplitude"``: in proportion to the single-diagram weight :math:`|A_i|^2`, as MadEvent's
  channels with ``sde_strategy = 1``. Only the matrix element knows it, so the history is
  chosen after a first evaluation, whose result is rescaled to the scales of that history.
* ``"propagator"``: in proportion to a product over the diagram's propagators of
  :math:`(|p^2|+m^2)/((p^2-m^2)^2+m^2\Gamma^2)`: the Breit-Wigner of ``sde_strategy =
  "denominators"`` near a pole, and :math:`1/|p^2|` for a massless line, as such a line
  enters :math:`|A_i|^2`. The clustering draws it from the momenta, before the matrix
  element, which needs no diagram weights.
* ``"auto"``: the first for Feynman-diagram matrix elements, the second for ``[amplicol]``
  subprocesses, which draw among the planar diagrams of the event's leading-colour flow.

``clustering_history = "diagram"`` clusters along the drawn diagram alone. Over all diagrams
at once (``clustering_history = "all_diagrams"``), the FxFx measure takes the jet of about half
of the ``q g > W q`` events into the core process, where the shower leaves it unmatched: the
merged jet rates of W + jets then dip by 15-20 % just above qCut.

.. list-table::
    :header-rows: 1
    :widths: 30 30 40

    * - ``run_card.dat``
      - ``run_card.toml``
      - Notes
    * - ``ickkw = 1``
      - ``scale.dynamical_scale_choice = "mlm"``
      - The events are clustered back and their scales set as in MadEvent. Merging is
        on when ``xqcut`` is positive as well.
    * - ``xqcut``
      - ``merging.xqcut``
      - ``0`` disables the merging cut.
    * - ``auto_ptj_mjj``
      - ``merging.auto_ptj_mjj``
      - ``true`` by default in both.
    * - ``maxjetflavor``
      - ``cuts.max_jet_flavor``
      - The heaviest quark that the clustering treats as a jet.
    * - ``pdfwgt``
      - ``beam.pdf_reweighting``
      - Hidden in both.
    * - ``d``
      - ``merging.jet_radius``
      - The jet radius :math:`D` of the clustering measure, 1 by default. Hidden in both.
        The shower matches the jets with the same value.
    * - ``sys_alpsfact``
      - ``systematics.alps``
      -

Cuts
----

MadEvent has one parameter per cut. MG7 has one entry per observable in ``[cuts]``, named
after the particle groups and the observable, as explained in :ref:`the run card page
<run-card-multiparticles>`. A bound that is switched off in MadEvent, such as a minimum of
zero, is simply left out.

.. list-table::
    :header-rows: 1
    :widths: 40 60

    * - ``run_card.dat``
      - ``run_card.toml``
    * - ``ptj``, ``ptb``, ``pta``, ``ptl`` and the ``max`` versions
      - ``jet-pt``, ``bottom-pt``, ``photon-pt``, ``lepton-pt`` with ``.min`` and ``.max``
    * - ``misset``, ``missetmax``
      - ``missing-pt.min``, ``missing-pt.max``
    * - ``etaj``, ``etab``, ``etaa``, ``etal``
      - ``jet-eta_abs.max``, ``bottom-eta_abs.max``, ``photon-eta_abs.max``,
        ``lepton-eta_abs.max``
    * - ``drjj``, ``drbb``, ``drll``, ``draa`` and the ``max`` versions
      - ``jet-delta_r``, ``bottom-delta_r``, ``lepton-delta_r``, ``photon-delta_r``
    * - ``drbj``, ``draj``, ``drab``, ``drbl``, ``drjl``, ``dral`` and the ``max`` versions
      - ``bottom-jet-delta_r``, ``photon-jet-delta_r``, ``photon-bottom-delta_r``,
        ``bottom-lepton-delta_r``, ``jet-lepton-delta_r``, ``photon-lepton-delta_r``
    * - ``mmjj``, ``mmbb``, ``mmaa`` and the ``max`` versions
      - ``jet-pair_mass``, ``bottom-pair_mass``, ``photon-pair_mass``
    * - ``mmll``, ``mmllmax``
      - ``lepton-sfos_pair_mass.min``, ``lepton-sfos_pair_mass.max``
    * - ``dsqrt_shat``, ``dsqrt_shatmax``
      - ``sqrt_s.min``, ``sqrt_s.max``
    * - ``etajmin``, ``etabmin``, ``etaamin``, ``etalmin``
      - ``jet-eta_abs.min``, ``bottom-eta_abs.min``, ``photon-eta_abs.min``,
        ``lepton-eta_abs.min``
    * - ``ej``, ``eb``, ``ea``, ``el`` and the ``max`` versions
      - ``jet-e``, ``bottom-e``, ``photon-e``, ``lepton-e`` with ``.min`` and ``.max``
    * - ``ptj1min`` to ``ptj4max``, ``ptl1min`` to ``ptl4max``
      - ``jet_1-pt`` to ``jet_4-pt`` and ``lepton_1-pt`` to ``lepton_4-pt`` with ``.min``
        and ``.max``
    * - ``xptj``, ``xptl``
      - ``jet_1-pt.min``, ``lepton_1-pt.min``. At least one particle passes if the hardest one
        does.
    * - ``htjmin``, ``htjmax``
      - ``jet-pt-sum.min``, ``jet-pt-sum.max``
    * - ``ihtmin``, ``ihtmax``
      - ``parton-pt-sum.min``, ``parton-pt-sum.max``, with a group ``parton`` that holds all
        quarks including the b quark and the gluon
    * - ``ht2min``, ``ht3min``, ``ht4min`` and the ``max`` versions
      - ``jet_1-jet_2-pt-sum``, ``jet_1-jet_2-jet_3-pt-sum``,
        ``jet_1-jet_2-jet_3-jet_4-pt-sum``
    * - ``ptllmin``, ``ptllmax``
      - ``alllepton-sum-pt.min``, ``alllepton-sum-pt.max``, with a group ``alllepton`` that
        holds the charged leptons and the neutrinos
    * - ``mmnl``, ``mmnlmax``
      - ``alllepton-sum-mass.min``, ``alllepton-sum-mass.max``
    * - ``ptheavy``
      - ``heavy_1-pt.min``, with a group ``heavy`` that holds the heavy particles of your
        process
    * - ``pt_min_pdg``, ``pt_max_pdg``, ``e_min_pdg``, ``e_max_pdg``, ``eta_min_pdg``,
        ``eta_max_pdg``
      - A group for the particle, for example ``top = [6, -6]``, and ``top-pt``,
        ``top-e`` or ``top-eta_abs`` with ``.min`` and ``.max``
    * - ``mxx_min_pdg``
      - ``top-pair_mass.min`` for the group ``top = [6, -6]``. Use ``top-sfos_pair_mass``
        instead if ``mxx_only_part_antipart`` is true.

The cut ``mmll`` only applies to pairs of same-flavor and opposite-sign leptons. The
observable ``sfos_pair_mass`` does the same.

The groups in the last rows are your own entries in ``[multiparticles]``. The page about the
:ref:`cut syntax <run-card-cuts>` explains how the selections, ``-sum-`` and ``-sum`` are
combined.

Decay widths
------------

``compute_widths`` and the ``auto`` widths of a ``param_card`` integrate the decays into
three bodies or more with madspace, like the rest of MG7, where MadEvent used to be run. The
two-body widths still come from the formulas of the model when it has them. Each decaying
particle is written as a decay output (``output mg7``) in a temporary directory and surveyed:
the integration takes milliseconds and the build is what there is to wait for. A build of at
least four subprocess directories (this holds for any mg7 run) precompiles the standard
headers first (``make PCH=1``, clang), which halves it. For the Higgs of the ``heft`` model up to three bodies, the whole
command takes 6 s, against 26 s with MadEvent.

``alpha_s`` of a decay is run from the ``alpha_s(m_Z)`` of the card up to the mass of the
decaying particle, with the same two-loop running as MadEvent. The widths of the two
integrators agree within the integration error (the ``--precision_channel`` of
``compute_widths``, 1% by default, is the relative precision aimed at for each channel).

The integrator is madspace. The ``--engine=madevent`` flag of ``compute_widths`` (or of an
``auto`` width of the card, ``DECAY 6 auto --engine=madevent``) selects the Fortran MadEvent
integration of the former releases instead::

    compute_widths t --body_decay=3 --engine=madevent

MG7 goes back to MadEvent on its own, with a warning, if madspace cannot compute the widths
and no engine was asked for with ``--engine``. The complex mass scheme is not available in
madspace: the widths are always computed with MadEvent then.

NLO widths
^^^^^^^^^^

``compute_widths --nlo`` computes the width at NLO. A model that comes with a dedicated code for
it (``SMWidth``, for the Standard Model: NLO QCD and EW for t, W and Z, HDECAY for the Higgs)
uses it. For the others the two-body decays that have a colour charge, in the decaying particle
or in a decay product, are run at NLO in QCD with MC@NLO (aMC@NLO at fixed order, one run per
kind of decay, up to four at a time). ``--nlo=smwidth`` and ``--nlo=mcatnlo`` choose the code.
``--corrections`` chooses the corrections of the MC@NLO runs, ``QCD`` (the default), ``QED`` (the
electroweak ones, ``EW`` is accepted too) or ``QCD+QED``; the electroweak corrections are for
every two-body decay, not only the coloured ones, and ask for a model with loop information
(``loop_qcd_qed_sm``). Asking for corrections is asking for MC@NLO, as SMWidth has both.
The model needs loop information: ``sm`` is replaced by ``loop_sm``, a model that cannot make
loops stops the computation of that decay, which keeps its LO width with a warning. The decays
into three bodies or more are always at LO (madspace, or MadEvent), so that
``--nlo --body_decay=3`` is the two-body decays at NLO and the three-body ones at LO, and
``--nlo --body_decay=2`` the two-body decays alone::

    compute_widths t w+ z h --nlo --body_decay=3

The result depends on the renormalisation scheme of the model: with the pole-mass Yukawa of
``loop_sm``, ``h > b b~`` gets a correction of -35%, which is the known
``1 + 4/3 alpha_s/pi (9/4 + 3/2 log(m_b^2/m_H^2))`` and not what a physical width with a running
Yukawa has.

The options also go in the param_card, after the ``auto`` of a width::

    DECAY  6 auto --nlo --body_decay=3
    DECAY 25 auto --body_decay=2
    DECAY 23 auto@NLO

(``auto@NLO`` is the older spelling of ``auto --nlo``.) The options are those of
``compute_widths``: ``--nlo``, ``--corrections``, ``--body_decay``, ``--precision_channel``,
``--min_br`` and ``--engine``. The widths with the same options are computed together, and
``set decay 6 auto --nlo --body_decay=3`` writes the same line from the card editor.

Validation against SMWidth
^^^^^^^^^^^^^^^^^^^^^^^^^^

The two NLO codes can be run on the same model, the Standard Model with SMWidth
(``loop_qcd_qed_sm``, alpha(MZ) scheme, with its default card: ``m_t`` = 173.3 GeV,
``m_H`` = 125 GeV, ``alpha_s(m_Z)`` = 0.118)::

    import model loop_qcd_qed_sm
    compute_widths t w+ z --nlo=smwidth      # NLO QCD and EW, a few seconds
    compute_widths t w+ z --nlo=mcatnlo      # NLO QCD, 4 runs of MC@NLO, about a minute

SMWidth adds the EW corrections to the QCD ones, which the default runs of MC@NLO (QCD) do not
have, so this first comparison is made on the QCD part (the electroweak one is below): the QCD-only column comes from the width functions of SMWidth called
with the orders ``(qcd, qed) = (1, 0)``, the LO column with ``(0, 0)``. The errors of the
MC@NLO column are the statistical ones of the runs (0.1%); the LO widths of the two codes agree
to 1e-4. Widths in GeV:

.. list-table::
    :header-rows: 1
    :widths: 10 14 18 22 16 20

    * - particle
      - LO
      - SMWidth, NLO QCD
      - MC@NLO, NLO QCD
      - MC@NLO / SMWidth
      - SMWidth, NLO QCD+EW (``--nlo``)
    * - ``t``
      - 1.5462
      - 1.4136
      - 1.4130 ± 0.0020
      - 0.9996 ± 0.0014
      - 1.3673
    * - ``w+``
      - 2.1049
      - 2.1586
      - 2.1576 ± 0.0022
      - 0.9995 ± 0.0010
      - 2.0847
    * - ``z``
      - 2.5138
      - 2.5793
      - 2.5783 ± 0.0020
      - 0.9996 ± 0.0008
      - 2.4888

The QCD corrections agree to 0.05%, which is within the statistical error. The EW corrections
that SMWidth also includes are -3.3% for the top, -3.4% for the W and -3.5% for the Z, relative
to the NLO QCD width. In MC@NLO the corrections are the ``NLO/LO`` of each two-body decay:
0.914 for ``t > w+ b``, 1.038 for ``w+ > u d~`` (``1 + alpha_s(m_W)/pi`` is 1.0383 in the
dedicated code) and 1.037 for ``z > q q~``.

The Higgs is not in the table: SMWidth returns the HDECAY total (running quark masses,
and the loop-induced ``gg``, ``a a`` and ``z a``), where MC@NLO has the tree-level decays only
and the Yukawa couplings of the model.

The electroweak corrections of the two-body decays can be run with MC@NLO too::

    compute_widths t w+ z --nlo --corrections=QED       # NLO EW, 8 runs, about two minutes
    compute_widths t w+ z --nlo --corrections=QCD+QED   # NLO QCD and EW

(the 17 two-body decays of these three particles are run in 8 distinct runs: the b is not a d,
its isospin partner being the top quark, but the light quarks of a type and the leptons
and the neutrinos of the families are alike). The same model and card give, in GeV (SMWidth
called with the orders ``(0, 1)`` for the electroweak corrections alone and ``(1, 1)`` for
both):

.. list-table::
    :header-rows: 1
    :widths: 8 12 16 20 20 18 24

    * - particle
      - LO
      - SMWidth, NLO EW
      - MC@NLO, NLO EW
      - MC@NLO / SMWidth
      - SMWidth, NLO QCD+EW
      - MC@NLO, NLO QCD+EW
    * - ``t``
      - 1.5462
      - 1.5245
      - 1.5260 ± 0.0034
      - 1.0010 ± 0.0022
      - 1.3918
      - 1.3900 ± 0.0021
    * - ``w+``
      - 2.1049
      - 2.0309
      - 2.0307 ± 0.0021
      - 0.9999 ± 0.0010
      - 2.0847
      - 2.0839 ± 0.0024
    * - ``z``
      - 2.5138
      - 2.4234
      - 2.4232 ± 0.0017
      - 0.9999 ± 0.0007
      - 2.4888
      - 2.4878 ± 0.0019

The two codes agree to 0.1% on the widths with the electroweak corrections, and to 0.13% (the
top quark) or 0.04% (W and Z) with the QCD and the electroweak ones. The top quark of SMWidth
is taken without the finite width of the W that ``compute_widths --nlo`` adds to it (1.3673
GeV): it is a three-body effect, not in a two-body decay. Channel by channel the electroweak
correction ``Gamma_NLO - Gamma_LO`` of MC@NLO is, in GeV (SMWidth in parentheses),
-0.02485 (-0.02477) for ``w+ > u d~``, -0.00818 (-0.00814) for ``w+ > l+ nu``, -0.01256
(-0.01230) for ``z > u u~``, -0.01337 (-0.01335) for ``z > d d~``, -0.01977 (-0.01973) for
``z > b b~``, -0.00273 (-0.00272) for ``z > l+ l-`` and -0.00359 (-0.00374) for
``z > nu nu~``, the last two within the statistical error.

Not supported yet
-----------------

The following MadEvent features have no MG7 equivalent. Settings for them are ignored.

* Matching and merging settings other than MLM (``ickkw = 1``, ``xqcut``,
  ``auto_ptj_mjj``, ``pdfwgt``) and CKKW-L (``ktdurham``, ``ptlund``, ``dparameter``,
  ``pdgs_for_merging_cut``): ``highestmult``, ``ktscheme``, ``alpsfact``, ``chcluster``,
  ``asrwgtflavor``, ``clusinfo``.
* Biasing: ``bias_module`` and ``bias_parameters``.
* Beam polarization other than that of EVA beams (``polbeam1``, ``polbeam2``), EVA on one
  beam only, and the ion masses ``mass_ion1`` and ``mass_ion2``. The ions of a gamma-UPC
  run are set with ``beam.nb_proton1`` and the like.
* Fixed factorization scales for the two beams, and the scale parameters
  ``mue_over_ref``, ``mue_ref_fixed`` and ``fixed_extra_scale``.
* Cuts that are not a bound on a single observable: ``cutuse = 1``, which accepts an event if
  any of the ordered jet cuts passes, and the vector-boson-fusion cuts ``xetamin`` and
  ``deltaeta``, which require the two hardest jets to lie in opposite hemispheres.
* Photon isolation: ``ptgmin``, ``r0gamma``, ``xn``, ``epsgamma``, ``isoem``.
* Helicity sampling: ``nhel``, ``limhel``, ``hel_recycling``, ``hel_filtering``,
  ``hel_splitamp``, ``hel_zeroamp``.
* Event output options: ``event_norm``, ``lhe_version``, ``boost_event``,
  ``systematics_program`` and ``systematics_arguments``.
