# MC@NLO shower interface

This note describes how events generated in aMC@NLO mode are showered, and
how the shower is kept consistent with the MC counterterms of the
short-distance cross section. User documentation is in
`Template/NLO/MCatNLO/README.shower`.

## Flow

1. Event generation (`reweight_and_collect_events`): before the events are
   collected, `mcatnlo_shower.contract_from_generation` records the matching
   choices in an `<MCatNLOMatching>` block of the run banner, which
   `collect_events.py` copies into the header of `events.lhe.gz`
   (`MCatNLOMatching` is in `template_header_keep_tags`; `banner.py` knows the
   tag, so MadSpin and reweighting keep it).
2. Showering (`run_mcatnlo`, also reached by `./bin/shower` and
   `./bin/generate_events` with the shower on):
   * `get_matching_contract` reads the block. For older event files,
     `legacy_contract` rebuilds it from the banner, the current cards and a
     scan of the event file, with a warning.
   * PYTHIA8: `prepare_pythia8_shower` builds the command file with
     `mcatnlo_shower.pythia8_settings`, and the driver with
     `build_pythia8_driver` (cached in `MCatNLO/build/PYTHIA8_<hash>`).
     The run directory receives `Pythia8.exe`, `Pythia8.cmd` and
     `mcatnlo_locked.dat`.
   * HERWIG6, PYTHIA6Q, PYTHIA6PT, HERWIG7: `banner_to_mcatnlo` writes
     `MCatNLO/banner.dat`, and `MCatNLO_MadFKS.inputs` sources the shell
     script `Scripts/MCatNLO_MadFKS_<shower>.Script`.
   * `shower_template.sh` runs each (split) job; `check_pythia8_logs`
     requires a successful matching check in every job log before output
     collection, including on batch clusters, and reports the event summaries.

## Shower masses of an accepted event

`add_write_info` puts the accepted event on the shower's mass shell. For an H
event of an initial-state sector, `put_on_MC_mshell_Hevin` boosts the beams and
`i_fks` from the Born c.m. frame to the event c.m. frame, sets the masses there
and boosts back.

* That boost has `exp(2|y|) = 1/(1-xi)`. The map samples `log(1-xi)` down to
  `xbar_j`, so 1e8 and more occurs for a light Born system. A boost written with
  `cosh` and `sinh` then has a relative error `epsilon/(1-xi)`: at
  `1-xi = 1.3e-8` the beams missed each other by 1.05e-6 GeV out of 77.5 GeV and
  `Error #1` stopped the run, about once in 4000 events of `u u~ > a g [QCD]`.
  `boost_z_onshell` takes the large light-cone component from the momentum and
  the small one from `p+ p- = m^2 + pt^2`, which keeps full precision. The check
  on the two beams is relative to their energy.
* The boost of the event to the lab frame in `add_write_info` undoes the same
  rapidity, so it uses `boost_z_onshell` too, with the masses that are written.
  With `cosh` and `sinh` the events of this process violated momentum
  conservation by up to 1e-7 of the largest energy and a 300 GeV photon had
  `m^2 = -0.01 GeV^2`. In 80000 events it is now at most 5e-12, and the mass
  shells hold to 6e-16 `E^2`.
* These points are physical and must not be rejected. With `ptj` or `ptgmin`,
  `set_tau_min` leaves the cuts out of the Born bound of initial-state sectors,
  because an H event can pass them when its Born does not. A hard photon and a
  hard gluon with a second, very soft gluon has a photon + soft gluon "Born" of
  MeV mass in the sector where the hard gluon is `i_fks`.
* `Inconsistent shat [nocms]` with `ecm computed = 0` is unrelated to the boost:
  `dot()` returns 0 below 1e-6, so `phspncheck_nocms` rejects any configuration
  with `shat < 2e-6 GeV^2` (`ecm < 1.41 MeV`).

`test_momentum_maps` (`mc_mass_shell_boost`) compares the routine with quadruple
precision for `1-xi` down to 1e-11, and checks momentum conservation in the lab.

## The matching contract

| Field | Meaning |
|---|---|
| `parton_shower` | shower of the MC counterterms; must match the run card |
| `mcatnlo_delta` | MC@NLO-Delta: per-dipole starting scales in the LHE file |
| `ickkw`, `ptj` | FxFx merging and its matrix-element cut |
| `max_n_matched_jets` | minimum allowed FxFx `njmax`, from `proc_characteristics`; -1 if unknown in older files |
| `qed_matching` | QED splittings are matched (`splitting_types` contains QED) |
| `pythia8_mmaxgamma` | `#Pythia8MMaxGamma` of `FKS_params.dat` |
| `fxfx_pythia8_finite_terms` | FxFx Sudakov finite terms (forced for PYTHIA8) |
| `born_coloured_partons` | coloured final-state particles of the Born production system (`TimeShower:nPartonsInBorn`); -1 if mixed |
| `nlo_resonance_decays` | resonances written in the events whose decay is part of the NLO calculation (coloured daughters, or charged ones with QED matching) |
| `npnlo_attribute` | the events carry the `npNLO` attribute |
| `fks_params_md5` | to notice cards changed after the generation |
| `legacy` | rebuilt for an old event file |

The last three event-dependent entries come from `scan_events`, which reads
the beginning of every event file produced by the integration channels.

## Pythia8 settings

`Pythia8Settings` holds three tiers:

* `INTERNAL`: run control and event input, never changed by the user;
* `LOCKED`: required by the PYTHIA8 MC counterterms (the simple shower model,
  FSR and ISR, starting scales,
  global-recoil scheme, recoil dead cone, `dipoleRecoil`, `rapidityOrder`,
  MEC policy, Delta, FxFx, QED matching, masses, beams). They are written
  last in the command file and listed in `mcatnlo_locked.dat`; the driver
  checks them after `Pythia::init()` and exits with status 3 on a mismatch.
  `pythia8_options` may override them only with
  `allow_unsafe_shower_options = T`;
* `FREE`: defaults (couplings, PDF, MPI, hadronisation, decays, seeds,
  FxFx `njmax`).

`PartonShowers:model = 1` is locked only where the installed version has
that switch. ISR remains locked off for ultraperipheral photon beams.
Turning off matched radiation otherwise needs the unsafe opt-in. With QED
matching, `qed_shower = F` is ignored with a warning.

FxFx `njmax` may exceed `max_n_matched_jets` to cover samples generated in
separate process directories. Its default, -1, uses the recorded maximum.
The effective `JetMatching:nJetMax`, including `pythia8_options`, must meet
this lower bound when it is known; it is not locked to an equality.

Required settings unknown to the installed Pythia8 version stop the run
(per-feature gating, from the `xmldoc` of the installation); unknown
defaults are dropped with a note. Matrix-element corrections follow
arXiv:2308.06389.

To add a requirement of the counterterms, lock it in `pythia8_settings`
with a `reason`, and add a test in
`tests/unit_tests/various/test_mcatnlo_shower.py`.

## Pythia8 driver

`Template/NLO/MCatNLO/pythia8/mcatnlo_pythia8.cc`, built with
`pythia8/Makefile` from `pythia8-config`:

* `MG5_ANALYSIS`: the Fortran analysis (`pyabeg`/`pyanal`/`pyaend`) reads
  `/HEPEVT/`, filled directly from the Pythia8 event record (no HepMC);
* `MG5_HEPMC=3|2`: HepMC3 or HepMC2 ascii events, following `hepmc_format`
  in the shower card. All the
  weights (nominal and variations) follow `event_norm` of the run card:
  unchanged for `average` and `bias` (they average to the cross section),
  rescaled by nTotal/nShower for `sum` (they sum to it). Each event also
  carries the running estimate of the total cross section (pb);
* it reads `Main:spareMode1` events of the LHE file (vetoed and failed
  events included, so that the normalisation is that of the events read)
  and prints `MG5_MCATNLO_CONTRACT` and `MG5_MCATNLO_SUMMARY` lines.

Exit status: 0 success, 1 set-up error, 2 too many failed events,
3 required settings changed.
