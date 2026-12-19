# `color_exchange=singlet`: colour-singlet exchange between the two beams

Design record for the process-definition keyword `color_exchange=singlet`
(user documentation: `docs/source/color_singlet_exchange.rst`).

## Goal

Easy generation of hadron-collider processes in which the two incoming partons
are only connected through colour singlets: vector-boson fusion, vector-boson
scattering, t-channel single top. At leading order (MG7 output) and at NLO in
QCD, fixed order and matched to a parton shower.

    generate p p > h j j QCD=0 color_exchange=singlet [QCD]

## Why two colour sectors and not a diagram filter

A filter that keeps the diagrams in which a colour-singlet propagator separates
the two incoming legs needs no new particle and touches no exporter. It is not
enough:

* At LO it keeps the interference between diagrams that differ by the exchange
  of identical final-state quarks between the two quark lines (t and u channel
  in `u u > h u u`). That is colour flowing from one proton to the other in the
  squared amplitude, and it is not part of the structure-function result.
* At NLO it is not infrared consistent for those channels. The loops with a
  gluon between the two quark lines would be filtered out, but their poles
  cancel the soft terms of the same interference in the real emission, where a
  gluon radiated by one line interferes with one radiated by the other. Dropping
  the interference between different assignments of the final-state quarks to
  the two lines is needed as well, and that is not a property of a diagram.
  (MadLoop already discards these loops for `[QCD]`, as they contain an
  electroweak boson: "not pure (QCD)-perturbation". With `$$` alone the
  identical-quark channels therefore have this mismatch.)

So the legs have to carry a label. The exact and consistent statement is "each
proton has its own copy of QCD, and the two copies share the electroweak
sector". Giving legs a native label would change diagram generation, loop
generation and FKS. A copy of the coloured particles in the model gives the
label for free: nothing in the generation of diagrams, loops, counterterms,
real emissions, colour links or symmetry factors has to know about it.

## Mechanism

1. `MadGraphCmd.extract_process` finds the keyword (`pop_color_exchange`) and
   calls `prepare_color_sectors`, which calls `Model.add_color_sector_copy`
   once per model. A model with flavour grouping is first loaded again without
   it.
2. `Model.add_color_sector_copy` (`madgraph/core/base_objects.py`) adds, in
   memory, a copy of every particle with `color != 1` (new PDG code
   9920000 + code, name with a `2` appended) and of every interaction with a
   coloured particle, of all types (base, R2, UV), with the loop particles and
   the wave-function counterterms of the particles pointing to the copies. The
   copies share masses, widths and couplings with the originals. They carry
   the PDG code of their original in `pdg_alias`; `Model.get_pdg_alias(pdg)`
   returns it (and returns any other code unchanged).
3. `ProcessDefinition.separate_color_sectors` distributes the legs: first
   incoming leg = originals, second incoming leg = copies, every other leg and
   the particles of `/`, `$`, `$$` and of a required s-channel = both. The
   decays of a decay chain get both on all legs. Combinations without diagrams
   disappear in the generation.

The UFO model, its restriction and the param_card are untouched: the copies are
skipped by `ParamCardWriter`.

## Where the copies disappear

Rule: generated code and metadata only see the PDG codes of the originals. The
copies remain in the names of processes and directories, and where codes are
compared for identity only.

* NLO (`madgraph/iolibs/export_fks.py`, `pdg_alias()`): the tables the Fortran
  code reads its PDG codes from: `fks_info.inc`, `leshouche_info`,
  `born_leshouche.inc`, `configs_and_props_info.dat`, `born_conf.inc`, the
  extra-counterterm tables, the parton-density calls of `parton_lum_*.f`,
  `initial_states_map.dat`, and `born_pdgs` of `born_support.json`.
* MG7 LO (`madgraph/iolibs/export_cpp.py`): one step,
  `ProcessExporterMG7.physical_process_info`, on the content of
  `subprocesses.json` just before it is written, after the crossing checks
  that identify processes by their codes. The matrix elements are called with
  a flavour index only. `proc_characteristics` is filled from the same view.
* Run-card and shower-card defaults: the builders get
  `base_objects.physical_processes(processes)`.

Internal codes are left in `real_channels_structure.json`, in the `sectors` of
`born_support.json` (identities used at output time), in `PID_LIST` of the
Born matrix element (identical-particle bookkeeping), in the mass, width and
colour look-up functions of `Source/MODEL`, and in `ProcessTables.h`.

## Changes to the NLO Fortran code

With the aliases, two different particles of a process can have the same PDG
code. Three places assumed that a gluon has all coloured partons as partners:

* Integrated soft term and its poles (`bornsoftvirtual` in `fks_singular.f`,
  `bornsoftvirtual_buffered` in `fks_buffered.f`, `getpoles`): the sum ran over
  the FKS partners of the soft gluon of one configuration. A gluon of one
  sector only has the partons of its sector as partners, which is right for the
  soft limit of a real emission (`sbornsoft`, unchanged) but misses the other
  sector in the term of the Born. `get_soft_link_legs` completes the list with
  the remaining coloured legs; the colour-linked Borns of two legs of different
  sectors vanish, as each sector is a colour singlet by itself. In a model
  without copies the list is unchanged, element by element.
* `ngluons` in `setfksfactor`: counts the gluons identical to `i_fks`
  (`same_gluon_species`).
* `Nf` in `coupl.inc` comes from `Model.get_nflav`, which does not count the
  copies: each gluon splits into the flavours of its own sector.

Not changed: `setup_proc_map` in `driver_mintMC.f` allows one final-state
`g > g g` configuration. A Born with final-state gluons in both sectors has
two; such a process is refused at generation time, for all NLO modes.

## Validation

* Unit tests: `tests/unit_tests/interface/test_color_exchange.py`.
* Matrix elements at single phase-space points, for quark lines of different
  flavours, where the Standard Model result (with `$$ z`) is the same quantity:
  Born `u c > h u c`; real emission `u c > h u c g` (the Standard Model value
  equals the sum of the two processes with the gluon of either sector); both
  gluon-initiated channels; one-loop finite part. Agreement to 12 digits or
  better.
* `u u > h u u QCD=0 color_exchange=singlet [QCD]`: the soft and collinear
  tests of all six FKS configurations, the tests of the shower subtraction
  terms and the cancellation of the poles (20 points) pass.
* MG7 LO output of `u c > h u c QCD=0 color_exchange=singlet`:
  `subprocesses.json`, `merged_subprocesses.json`, `proc_characteristics`,
  `run_card.toml` and `param_card.dat` are identical to those of the Standard
  Model process.

Not done: a comparison of integrated cross sections, an event-generation run at
LO or at NLO, and a shower run.

## What is refused

A wrong or meaningless use stops at generation or output time with an
`InvalidCmd`:

* a mode other than `all`/`singlet`, the keyword on a decay, a process with one
  incoming particle (`extract_process`, `separate_color_sectors`);
* an incoming particle that is, or can be, a colour singlet: lepton collisions,
  DIS, incoming photons (`separate_color_sectors`). The statement is about the
  colour of two hadrons, and what a colour singlet splits into belongs to
  neither sector;
* at NLO, a Born with final-state gluons of both sectors
  (`fks_base.refuse_unsupported_color_sectors`, on the Born amplitudes before
  the real emission is generated), see the Fortran section;
* perturbations other than `[QCD]`, interference processes (`extract_process`);
* `[amplicol]` and any other matrix-element backend (`add_backend_process`);
* processes already generated with flavour grouping (`prepare_color_sectors`);
* `output madevent` (`do_output`);
* coloured particles that are colour connected to neither beam, in the core
  process or in a decay (`diagram_generation.refuse_free_color_islands`, with
  `has_free_color_island`): they exist for both sectors and would be counted
  twice. The decay of a colour singlet written as a decay chain is the
  supported form: `separate_color_sectors` leaves its legs with the original
  particles. At NLO the check runs on the Born amplitudes, before the real
  emission is generated.

A process without colour-singlet exchange has no diagrams and fails as any such
process.

MadSpin and the reweighting generate the matrix elements again from the proc
card of the events, so with the copies, and then look up each event by its PDG
codes, which are those of the originals: no event would match. Nor can it be
repaired from the event file, which does not say which parton belongs to which
beam (Z fusion and W fusion in `u d > h u d` have the same PDG codes). Both are
refused, at three levels:

* the exporters set the process characteristic `color_singlet_exchange`;
* at launch, before the events are generated: the NLO run interface makes the
  two switches unavailable and `refuse_tools_for_color_singlet_exchange` stops
  for a switch that is on or a card left in `Cards`; the MG7 launch and its
  `reweight` command stop on `postprocess.color_singlet_exchange_refusal`
  (which covers the MadtRex backend as well);
* MadSpin and the reweighting module themselves, on the import of an event
  file whose proc card has the keyword
  (`Banner.color_singlet_exchange_processes`), in any mode.

Not refused: jet merging, and the outputs other than `madevent` that use PDG
codes outside the matrix elements.

## Local initial-final recoil for the Pythia8 matching

Branch `initial_dipole_recoil` combines this feature with the local-recoil
MC@NLO matching that was written for t-channel single top
(`dev/notes/single_top_local_recoil.tex`, `FKSPythiaLocalRecoil=1` in
`FKS_params.dat`). That matching assumes that every coloured Born parton sits
on one initial-final quark line, so that an emission has one dipole and its
recoil stays within it, as in Pythia8 with `SpaceShower:dipoleRecoil=on`.

With `color_exchange=singlet` this is the structure of every partonic channel
of vector-boson fusion and scattering:

- each Born process has one colour flow (`u d > h u d` has two in the Standard
  Model, from W and from Z exchange; here they are the separate processes
  `u d2 > h u d2` and `u d2 > h d u2`);
- a real-emission process has the gluon of one sector only, so its shower
  histories are the two FKS orientations of one dipole. The histories are
  matched on the internal particle codes (`fks_common.external_process_identity`),
  which keeps `g` and `g2` apart although both are written as 21. Checked in
  `Source/BornSupport/registry.json` of `u u > h u u`: the sectors of
  `u u2 > h u u2 g` have the histories (6,1) and (6,4) and those of
  `... g2` have (6,2) and (6,5).

The maps and the counterterm were already written for a general pair of an
incoming quark and its outgoing partner, with all other momenta untouched.
The only place tied to single top was the selector
`mc_select_pythia_pair` (`mc_native_runtime.f`). It now accepts a Born with

- two massless incoming quarks, hadron beams, QCD corrections only;
- one colour flow, in which each incoming quark has its own outgoing partner;
- exactly two coloured final-state particles, the partners: massless quarks, or
  a massive top (the kernels are those of a massless line and of the top line);
- any number of colour singlets;
- no coloured massive s-channel propagator (a decaying top: the partner would
  be a decay product, and the shower sees the top).

and stops with a message otherwise. At shower time, events whose NLO part has
a decay into coloured particles are refused as well (`mcatnlo_shower.py`).

`get_color.f` now also lists the original PDG codes of copied particles: the
propagator tables hold those codes, and a process in which a flavour only
occurs as a copy would otherwise stop with "No color given for pdg".

Checks (one core): the selector unit test for four- and five-leg Born
processes; for `u u > h u u QCD=0 color_exchange=singlet [QCD]` with
`FKSPythiaLocalRecoil=1`, `test_ME`, `test_MC` (soft and collinear limits of
the six FKS configurations) and `check_poles` pass, and a 100-event run
without shower goes through, with events that only carry Standard Model codes,
two separate colour lines and `pythia8_local_recoil = T` in the matching
block; the single-top process `u b > t d $$ w+ w- [QCD]` passes the same
three tests after the merge with main. Not done: any run with Pythia8 (it is
not installed on the machine used), any comparison of distributions, and any
cross section beyond that smoke run.

## Limitations and possible follow-ups

* Flavour grouping is off for these processes. The grouped model could be
  copied as well: the merged pseudo-particle gets a copy whose members are the
  copies of the flavours, and the flavour-indexed couplings can be shared.
* The beams are not recognised as mirror images of each other, so both
  `u d2` and `d u2` are generated.
* Coloured decay products of colour singlets are only available through a
  decay chain. A third sector for them would allow the off-shell case.
* Only `[QCD]` corrections: a closed quark loop attached to colour singlets
  only would be counted for both sectors.
* The legacy `output madevent` is refused.
