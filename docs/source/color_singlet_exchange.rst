Colour-singlet exchange between the beams
=========================================

Vector-boson fusion, vector-boson scattering and t-channel single-top production are
usually defined in the *structure-function approach*: the two incoming partons only
interact through the exchange of colour singlets (W, Z, photon, Higgs), and no colour
flows from one proton to the other. Adding ``color_exchange=singlet`` to a process
definition generates the process in that approach:

.. code-block:: text

    generate p p > h j j QCD=0 color_exchange=singlet
    generate p p > h j j QCD=0 color_exchange=singlet [QCD]
    generate p p > t b~ j QCD=1 QED=2 color_exchange=singlet
    generate p p > w+ w+ j j QCD=0 color_exchange=singlet, w+ > l+ vl

``colour_exchange`` is accepted as well. ``color_exchange=all``, the default, is the
complete result.

What is left out
----------------

Compared to the complete result, the following contributions are absent, at leading
order and at next-to-leading order in QCD:

* the annihilation of the two incoming partons, and with it all s-channel
  contributions (``q q~ > V > ...``, associated production with a hadronically
  decaying vector boson);
* a gluon exchanged between the two incoming partons or the partons they radiate, at
  tree level and in loops;
* a parton from one beam attaching to the quark line of the other one, for instance in
  the gluon-initiated real emission;
* the interference between diagrams that only differ by the exchange of identical
  final-state quarks between the two quark lines (the t- and u-channel exchange in
  ``u u > h u u``).

What remains is gauge invariant and infrared finite. It is what is obtained when each
proton comes with its own copy of QCD, the two copies sharing the electroweak sector.
This goes beyond excluding s-channel vector bosons with ``$$``, which keeps the
interference between identical quarks and, with it, the colour-suppressed terms in
which a gluon connects the two quark lines.

How it works
------------

MadGraph7 adds to the model a copy of every coloured particle, with a copy of all the
interactions it takes part in. The copies are named after their original, with a
``2`` appended: ``u2``, ``d2~``, ``g2``, ``t2``. They have the mass, width and
couplings of the original. A gluon only couples to the quarks of its own set, and the
colour singlets couple to both sets. The partons of the first beam are taken from
the originals, the partons of the second beam from the copies, and every other
particle of the process definition stands for both. The combinations that no diagram
allows are dropped, as any other process without diagrams.

The copies show up in the names of the processes and of their directories
(``u u2 > h u u2``, ``P0_uu2_huu2``). Everywhere else they are the particle they are a
copy of: in the parton densities, in the jet definition and the cuts, in the event
files and for the parton shower. The cards are those of the original model.

Nothing has to be defined by hand. ``p`` and ``j`` keep their usual meaning, and the
particles named in ``/``, ``$``, ``$$`` and in a required s-channel stand for the
particle and its copy.

Scope
-----

* The default (MG7) output at leading order, and the NLO output for ``[QCD]``
  corrections, at fixed order and matched to a parton shower. ``output madevent`` is
  not supported.
* Flavour grouping is switched off for these processes: the model is loaded again
  with ``apply_flavor_grouping = False`` if needed.
* Coloured particles that come from a colour singlet, like the quarks of a W, Z or
  Higgs decay, are colour connected to neither beam. Write such a decay as a decay
  chain (``p p > h j j color_exchange=singlet, h > b b~``): its products are then
  the original particles, counted once. A process that has them without a decay
  chain (``p p > j j j j QCD=0``, or the three-body decay ``t > b j j``) is refused,
  as they would be counted for both sets.
* ``[amplicol]`` and interference processes are not supported.
* MadSpin and the reweighting are not available for these events, and are refused
  when the run is launched. Both find the matrix element of an event from its PDG
  codes, and the events do not record which parton belongs to which beam. At leading
  order, write the decays in the process definition.
* Not tested, and not refused: jet merging (MLM, FxFx).
* A parton shower does not know about the two sets. It keeps the colour connections
  of the event, which never link the two beams, but its recoil scheme may: see the
  next section for Pythia8.
* At NLO, a Born process with final-state gluons radiated by both beams (such as
  vector-boson fusion with four jets) is refused.
* Both incoming particles have to be coloured partons. Lepton collisions, deep
  inelastic scattering and processes that allow for an incoming photon are refused.

Matching to the Pythia8 dipole recoil
-------------------------------------

With its default (global) recoil for initial-state radiation, Pythia8 lets an emission
from one quark line change the momenta of the other line. For vector-boson fusion the
recommended setting is ``SpaceShower:dipoleRecoil = on``: the recoil of an emission
stays within the dipole formed by an incoming quark and the outgoing quark it is colour
connected to. The MC@NLO matching has to use the same recoil. It is switched on in
``Cards/FKS_params.dat`` of an NLO output, before the events are generated:

.. code-block:: text

    #FKSPythiaLocalRecoil
    1
    #MCExplicitKLSum
    .true.
    #FKSExplicitSum
    .true.

together with ``parton_shower = PYTHIA8`` in the run card, without merging
(``ickkw = 0``) and without ``mcatnlo_delta``. The event file records the choice, and
the shower is then run with the dipole recoil; the settings that the matching relies
on cannot be changed in the shower card.

This matching is available for QCD corrections to processes whose Born consists of two
quark lines and colour singlets: two incoming massless quarks, each colour connected
to its own outgoing quark, and no other coloured particle. Generated with
``color_exchange=singlet``, that holds for all partonic channels of vector-boson
fusion,

.. code-block:: text

    generate p p > h j j QCD=0 color_exchange=singlet [QCD]

and of vector-boson scattering with stable or leptonically decaying vector bosons
(not tested). The outgoing quark of a line may be a top quark: t-channel single-top
production (``p p > t j $$ w+ w- [QCD]``) and top-pair production through the
exchange of a W boson (``b b~ > t t~ QCD=0 color_exchange=singlet [QCD]``) are of
this kind. The run stops with a message for other processes: with gluons at the Born
level, with more than one colour flow (vector-boson fusion without
``color_exchange=singlet``), or with a decay into quarks.
