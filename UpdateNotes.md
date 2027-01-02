# Update notes for MadGraph7 (in reverse time order)

<!-- Add a new entry under the matching category of the version in progress:
     a first line in bold saying what changed for the user, then the details,
     starting with your initials. -->

## 1.1.0 (XX/01/27)

### Changes of behaviour

- **`[amplicol]`: the flavours that differ only in massless quark flavours share one program.**
  TH: this is the MG option `amplicol_flavor_unions`, on by default. The events are
  statistically equivalent to those of one program per flavour class. For unmerged VEGAS runs
  with the same seed (with `amplicol_flavor_union_crossing` turned off) they are the same up to
  rounding. `set amplicol_flavor_unions False` before `output` turns it off.
- **The pyAmpliCol recurrence export (`pyamplicol export-recurrence`) writes schema_version 3.**
  TH: it is used for every file, and now describes the layout only. A sorted
  `required_features` list says what a reader must implement (`batched-f64.v1`,
  `weyl-energy-sign-helicity.v1`, `pattern-resolved-unions.v1`, `crossed-members.v1` and
  `intrinsic:<name>` per named vertex or propagator); a reader refuses a file with an unknown
  feature. `execution_semantics` is removed: `rusticol-batched-f64-v1` is `batched-f64.v1`, v2 is
  `batched-f64.v1` + `weyl-energy-sign-helicity.v1`.

### Performance

- **`[amplicol]`: fewer leading-colour programs, by joining the crossings of a flavour union.**
  TH: for example `q g > q g` with `g g > q q~`: 4 programs instead of 10 for `p p > j j j j` and
  5 instead of 14 for 6j, so a shorter leading-colour generation and a lower run memory (the
  full-colour artifact follows it with selector-only full colour, see the next entry). With the
  full-colour artifact uncrossed, the CPU time per weighted event is not higher: 5-8% lower at 4j
  and 6j, within noise to 4% lower at 5j (with and without MLM merging). The events are
  statistically equivalent to those without it. This is the MG option
  `amplicol_flavor_union_crossing`, on by default; `set amplicol_flavor_union_crossing False`
  before `output` turns it off.
- **`[amplicol]`: the full-colour artifact keeps only the programs that evaluate one helicity per
  point**, all that the full-colour pass needs.
  TH: the full-colour generation is shorter (summed process time 64% lower at `p p > 5j` and 83%
  lower at 6j, with 0.7 instead of 4.1 GiB peak memory at 6j), with the same matrix elements up to
  rounding. The CPU time per weighted event is the same within noise at 4j and 5j and 1-5% lower
  at 6j; the peak memory of a run is 2-27% lower. With `amplicol_flavor_union_crossing` its unions
  then also join crossed flavours, e.g. 4 full-colour programs instead of 10 for `p p > j j j j`
  and 4 instead of 11 for 5j. This is the MG option `amplicol_selector_only_full_colour`, on by
  default; `set amplicol_selector_only_full_colour False` before `output` keeps the
  helicity-summed programs and the uncrossed full-colour unions.

## 1.0.1 (01/01/27)

Categories:
[New features](#new-features) ·
[Changes of behaviour](#changes-of-behaviour) ·
[Performance](#performance) ·
[LO flavour grouping](#fixes-lo-flavour-grouping) ·
[UFO models and matrix elements](#fixes-ufo-models-and-matrix-elements) ·
[NLO and MC@NLO](#fixes-nlo-and-mcnlo) ·
[MadSpin](#fixes-madspin) ·
[Reweighting](#fixes-reweighting) ·
[mg7 / MadSpace](#fixes-mg7--madspace) ·
[madevent and other outputs](#fixes-madevent-and-other-outputs) ·
[Running and interface](#fixes-running-and-interface)

In the fixes, **[wrong results]** marks an issue that gave wrong numbers or wrong events, most
often without any message. The others are crashes, refusals or display problems.

### New features

- **Fixes and features of MG5aMC 3.8.2 are included.**
  OM: new are NLO+PS events for decays of a colour-neutral particle (`z > j j [QCD]`), without
  MC@NLO-Delta or FxFx, and the MadSpin option `pure_interference_full` (all the interference
  between polarisations).

### Changes of behaviour

These can change the output of an existing setup even where nothing was broken.

- **MC@NLO events no longer all have the same absolute weight.** **[wrong results]**
  OM: the sum of the event weights differed from the integrated cross section (+0.9% for
  `e+ e- > j j`, +4.6% for the real emission of `p p > e+ e- j j`, negative with a narrow peak),
  in all releases. The part of a point above the upper bound of the event generation was lost.
  Such events now have their true weight, and a few can be heavy, in particular with a narrow
  peak (see the summary of the run). For `event_norm=sum` the weights stay equal, and a warning
  gives the estimated bias. The cross sections printed by the code were right.
- **New NLO run_card parameter `max_overweight_truncation` (default 0.01), for MC@NLO events.**
  OM: it is the largest fraction of the cross section carried by the events with a larger weight
  than the others. The upper bound of the event generation is raised to respect it, no weight
  is cut. The event generation is slower (from 1 to 10 minutes on average for four leptons, in a
  run of 80 minutes). 0 or a negative value removes the limit.
- **An unset `nb_core` now means the cores available to the process.**
  OM: these are the allocation of a batch job or the CPU quota of a container, not all the cores
  of the machine (a job of 16 cores on a node with 192 cores started up to 192 processes). The
  same holds for the default -1 of `cluster.parallel_jobs`, and for the threads of pigz (which
  ignored `nb_core` for the events of MC@NLO).
- **Scripted runs (`./bin/madgraph FILE`) use the precompiled wheel at the first launch**
  instead of compiling from source. OM.
- **Reweighting of NLO samples defaults to `change mode NLO`.** **[wrong results]**
  OM: without `change mode` in the reweight_card the weights were not the NLO ones that this
  default promises. For events generated at LO (aMC@LO) the default is LO. A `change rwgt_dir`
  directory first used for LO weights has no virtual: NLO weights from it now stop with a
  message.

### Performance

- **Faster generation with flavour grouping.**
  OM: `p p > w+ w+ j j` with a CKM matrix goes from 8 min to 73 s.

### Fixes: LO flavour grouping

Flavour grouping is the default at LO.

- **[wrong results] Wrong rates in processes with decays, polarised particles or different
  beams**, in all releases up to 1.0.0 (`apply_flavor_grouping False` was right). OM:
  - mg7: identical particles that decay to different members of a group had the symmetry factor
    of the identical case (`p p > z z, z > l+ l-` was 25% too low);
  - the same for the crossed processes of the scalar C++ output (`--crossing_table=all`);
  - two processes that differ by which leg has which quark were taken for the same one
    (`e+ e- > z q q~, z > q q~`; `q q > z q{L} q{R}`; beams with some flavours in common only);
  - two decays with the same grouped legs but other diagrams were counted twice (MSSM).
- **[wrong results] Wrong matrix elements in BSM models where u and d differ only in a later
  color/Lorentz structure of a vertex.**
  OM: only the first structure was compared between two flavours, so that for a Z' with the
  same right-handed coupling but not the same left-handed one, both silently got the matrix
  element of one of them. If a flavour has only some of the structures, the Fortran outputs
  could crash, or the code did not compile. The sm is not affected.
- **[wrong results] A restriction that names only some of the grouped flavours was silently
  ignored.** OM.
- **[wrong results] `set ignore_six_quark_processes <label>` did nothing.**
  OM: the label holds u d s c and the legs the merged particle. The same processes are now
  removed with and without grouping. A label with only some of the flavors of a group is
  refused when the generated process has both flavors to keep and to ignore. A label changed
  after `generate` no longer applies to the decay chains at the output.
- **[wrong results] madevent output, some resonances of the events had the wrong charge**
  (`w+ > d u~`), and with `sde_strategy=2` also the wrong flavours (`z > u d~`).
  OM: the momenta, colour flow and cross section were right. With `sde_strategy=2` a flavour is
  now only generated in the channels of its own diagrams.
- **[wrong results] madevent output with `set group_subprocesses False`: one order of the beams
  was missing**, hence a too low rate.
  OM: d u without u d in `q q > q q QCD=0`.
- **`output mg7_v5` and the C++ column of `check language` gave |M|^2 = 0 for some quarks.**
  **[wrong results]**
  OM: for the d quark when the model has five massless quarks (`g d > z d` with sm-no_b_mass),
  and for a grouped flavour with a running coupling (`g u > go ul` in the MSSM). The mg7,
  standalone and Fortran outputs were right.
- **`output madevent` and `standalone_fortran` stopped with "No diagram left after trimming for
  flavor".**
  OM: this happened when one group of subprocesses has no allowed flavour (`g g l- vl~` in
  `u u~ > j j l- vl~`), or one of several definitions with decays. It is now left out.
- **mg7 event generation stopped for charged leptons in models with a particle of PDG code 82**
  (the ghost of loop_sm and of many NLO models).
  OM: also for MadSpin with the mg7 decay generator. The default run_card of such processes is
  also corrected.

### Fixes: UFO models and matrix elements

- **[wrong results] Wrong left- and right-handed couplings after the import of some UFO models**
  with flavour grouping (the default, LO).
  OM: without any message, for a fermion-fermion-vector vertex written with two couplings, if
  the model defines them in another order than the vertex, or if the Lorentz structure has a
  factor like 2/3. The right-handed photon coupling of the quarks was -3 times (d) or 3 times
  (u) the correct one in 2HDM_UFO. Some variants of DMsimp_s_spin1, dark Z and left-right
  models were affected too, the shipped models are not. Such vertices could also stop the
  import (SMEFTsim, or a purely left-handed Z in the FD gauge).
- **[wrong results] Vertices of two Dirac fermions that violate fermion number** (leptoquarks,
  diquarks, charginos), at LO and NLO, in both madevent and mg7 outputs.
  OM: with flavour grouping (the default) the flavor was read from the wrong leg:
  `u u~ > e+ e-` by S1 exchange gave 0, and `s s~ > x1+ x1-` in the MSSM was wrong. With a
  vector leptoquark or diquark, the left- and right-handed couplings were exchanged, with and
  without flavor grouping.
- **[wrong results] `csc` and `sec` in the parameters or couplings of a UFO model were swapped**
  in the C++ (mg7, standalone) and quadruple precision Fortran outputs. OM.
- **The C++/GPU output (mg7, standalone) did not compile for models with a complex alpha_s
  dependent coupling** written as a complex number divided by a real expression, like
  `complex/(2.*param)`. OM.
- **Some models with EW loops did not compile with MadMatrix** (e.g. NLO with
  `--me_exporter=mg7` and loop_qcd_qed_sm_Gmu_forSudakov).
  OM: the constant parameters that a process does not use are no longer written in
  Parameters.cc. `umami_get_parameter` still finds all the param_card parameters, but a derived
  one only if the process needs it.
- **An NLO or loop process generated after an LO one using the FD gauge automatically** gave
  wrong orders and a crash at the output.
  OM: the model was used with flavour grouping.

### Fixes: NLO and MC@NLO

- **[wrong results] Wrong virtual for some orders of the external legs** in processes with
  Majorana fermions or fermion number violation.
  OM: `g u~ > ul~ go` in the MSSM, `e+ e- > u u~` with a leptoquark: loops cut on a fermion with
  flipped fermion flow had the wrong sign. With `loop_optimized_output False` they were wrong
  for more processes (`g u > ul go`).
- **[wrong results] EW Sudakov corrections (`--ewsudakov`): at fixed order the parameter
  renormalization was missing.**
  RW+OM: the generation of events also never finished (both since v0.4.0). The reweighting
  (`change include_sudakov True`) was not affected.
- **[wrong results] MC@NLO events with FxFx merging and the hidden `vector_size > 1`** (default
  1): the `<clustering>` line of an H event could be that of another event.
  OM: rates and momenta were right.
- **Event generation with mixed QCD and QED orders stopped with "more than one possibility for
  clustering"** (`p p > t t~ [LOonly=QCD QED]`).
  OM: the t t~ pair can come from a gluon or from a photon/Z. A light quark pair that recoils
  against another particle still stops: there, the scale depends on the diagram.
- **`--me_exporter=mg7`: cluster jobs stopped with `cluster_temp_path` or on Condor.**
  OM: the MadMatrix files were not copied to the node.
- **`--me_exporter=mg7` with `low_mem_multicore_nlo_generation True` wrote a stray file
  EvaluateDiagrams.inc** in the directory MadGraph was started from. OM.
- **macOS: after a quick change of precision or library tag, the bridge to the MadMatrix real
  matrix elements could still load the library of the previous build.** OM.

### Fixes: MadSpin

An existing `ms_dir` is affected by some of these fixes: see the entries below.

- **[wrong results] With flavour grouping, a quark of a decay could be exchanged with a jet**,
  which gave a wrong matrix element without message.
  OM: also in the python interface of `output standalone` (madmatrix/density.py). MadSpin was
  affected if the production has a decay (`p p > w+ z j j, z > q q~`, w+ decayed by MadSpin).
  An existing `ms_dir` has to be made again.
- **[wrong results] `spinmode madspin_v1` with flavour grouping: wrong decay angles and
  helicities** for two equal particles that decay to different flavours
  (`p p > z z, z > q q~`).
  OM: for one of the two orders of the decays, u u~ then d d~ had their momenta and helicities
  exchanged in the matrix element. The rate was right.
- **[wrong results] Sequential unweighting: wrong mass distribution of a decayed particle if the
  threshold of its decay is inside its Breit-Wigner window** (`h2 > t t~` with MH2 = 400 GeV:
  mean mass 26 GeV too high for a width of 25 GeV).
  OM: this is the default of spinmode PA, and of madspin with three decays or more.
  `set unweighting sequential_global_retry` did not end in this case. An existing `ms_dir`
  measures its maximum weights again.
- **[wrong results] With the madevent decay generator, decays generated together could have
  wrong fractions** (`h > t t~` and `h > b b~`).
  OM: for a constant matrix element (`h > t t~`, `z > b b~`) madevent could lose most of the
  events when many were asked. This affected `set decay_generator madevent` (or MadSpin without
  MadSpace). MadSpin now also corrects the fractions if a decay has too few events for another
  reason.
- **Very low efficiency and overweight events with mg7 for tau decays in a chain.**
  OM: in the default spinmode the unweighting of such a chain depended on the rounding of the
  momenta (propagator of the tau). The matrix elements of MadSpin now use a width of at least
  1e-6 times the mass there.
- **Decays of very energetic light particles stopped** (taus above about 1 TeV).
  OM: with `inconsistent decay boost` (spinmode PA), or violated momentum conservation by up to
  0.3 GeV (spinmode none), due to the rounding of the momenta in the event file. The default
  spinmode stopped for two taus with MadSpinDegenerateWeight (overflow, numpy >= 2 only).
- **The offshell spinmodes could stop if a decay could not have the mass drawn for it.**
  OM: another mass is drawn now. With `decay_output = weighted` or `pure_interference`, which
  have one draw per event, the event has a zero weight.
- **`set density_debug True` works again**: it stopped with "No module named 'all_matrix2py'".
  OM: it checks the density matrices against the matrix element of the production with its
  decays and needs `set unweighting joint`. A warning says when the check is ignored by the
  sequential unweighting.

### Fixes: reweighting

- **[wrong results] With several processes for the same particles, all events could silently get
  the matrix element of one of them** (`e+ e- > z z` plus `e+ e- > z h`, decays to `ta+ ta-`),
  density mode included.
  OM: the decaying particles of the event now tell which one to use, else it stops.
- **[wrong results] With flavour grouping, a quark of a decay and one of the production could be
  exchanged** (`p p > z j, z > j j`), and some valid samples stopped with
  "Invalid matrix element". OM.
- **[wrong results] Density mode gave the complex conjugate of the density matrix.** VD.
- **`change use_eventid True` stops if the events do not have the process numbers of the process
  card** (mg7 events: 0). **[wrong results]**
  OM: all events silently got the first process.
- **[wrong results] `change boost` gave wrong momenta if the selected particles were at rest
  already**, and stopped with a function that returns True or False
  (`lambda p: p.pid==23`).
  OM: a single selected particle is now exactly at rest after the boost: with helicity
  reweighting, the weights depended on the rounding of its momentum.

### Fixes: mg7 / MadSpace

- **Decays with two levels stopped with "Invalid shape" in SubchannelWeights**
  (`z > ta+ ta-, ta- > vt e- ve~, ...`).
  OM: also as decays of MadSpin (`decay_generator = mg7`, the default), and for a decay with
  `sde_strategy = denominators`.
- **[wrong results] A very narrow resonance (tau) was missing in some of the events** (0.4% of
  `e+ e- > ta+ ta-` with tau decays at 1 TeV).
  OM: the momenta were right.
- **MadNIS training stopped with "keys and values must have the same size" without PDFs** (lepton
  beams, decays).
  OM: this needs a subprocess with several quark flavors, with flavor grouping
  (`e+ e- > q qx g g g` at 100k events). Shorter runs are often not trained and did not stop.

### Fixes: madevent and other outputs

- **[wrong results] Crossing symmetry (the default since v0.4.0) with `sde_strategy=1`: some
  resonances of crossed subprocesses were never written in the events** (the Z of
  `u u~ > g u u~`, taken from `u u > g u u`).
  OM: the cross section and the momenta were right.
- **[wrong results] MLM merging (`ickkw=1`): a few events with a wrong resonance and colour
  flow** (4 of 6000 for `g u > w+ w- > 5j`).
  OM: the clustering could take a pair of partons for a resonance because the previous event,
  from another channel, had one there. With `vector_size > 1` some resonances of the events were
  also missing or far off shell.
- **[wrong results] Two definitions with the same particles: some channels were counted twice,
  others lost** (`p p > j j QED=0 @1` plus `p p > j j QCD=0 @2`, output madevent and
  standalone_fortran).
  OM: two different matrix elements with the same `@N` and the same particles are now refused.
- **[wrong results] Polarised processes: a process that reuses the diagrams of another one kept
  its polarisations** (`e+ e- > w+{0} w-{T}`), and which polarised particle has which decay was
  ignored. OM.
- **`output matchbox_cpp`: the process code (CPPProcess.cc) did not compile, for any process.**
  OM: `calculate_wavefunctions` takes the flavour of each leg as third argument.

### Fixes: running and interface

- **NLO `launch -n NAME` with the name of an existing run deleted that run and stopped.**
  OM: a run with a name is now also in the results table (crossx.html) under that name. A launch
  without a name replaced the result of the previous run of the same session.
- **crossx.html: the results table was shifted after each run that stopped before producing
  events.**
  OM: such a run now has its own line with its banner.
- **NLO launch menu: `madanalysis=HADRON` stopped with an AttributeError.**
  OM: also in input/default_switch.txt. It is the same as `ON`.
- **An `add process` refused as a duplicate left its first subprocesses in the process list**
  (they were written by the next output). OM.

## 1.0.0 (16/12/26)

- MG7: First release of MG7
