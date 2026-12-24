c**************************************************************
c    run.inc 
c**************************************************************
c
c     Scales
c
      real*8          scale,scalefact,ellissextonfact,alpsfact,mue_ref_fixed,mue_over_ref
      integer         ickkw,nhmult,dynamical_scale_choice
      logical         fixed_ren_scale,fixed_fac_scale,fixed_couplings,hmult,fixed_extra_scale
      common/to_scale/scale,scalefact,ellissextonfact,alpsfact,mue_ref_fixed,mue_over_ref,
     $                ickkw,nhmult,dynamical_scale_choice,
     $                fixed_ren_scale,fixed_fac_scale,fixed_couplings,hmult,fixed_extra_scale

c Same as fixed_ren_scale and fixed_fac_scale, for Ellis-Sexton scale
      logical         fixed_QES_scale
      common /cfxQES/ fixed_QES_scale

c Ratios of current values of scales over their reference values. The
c latter may be fixed or dynamic
      double precision    muR_over_ref,muF1_over_ref,muF2_over_ref,
     &                    QES_over_ref,muF_over_ref
      common/cscales_fact/muR_over_ref,muF1_over_ref,muF2_over_ref,
     &                    QES_over_ref,muF_over_ref

c Values of fixed reference scales, to be given in input
      double precision            muR_ref_fixed,muF1_ref_fixed,
     &                            muF2_ref_fixed,QES_ref_fixed,muF_ref_fixed
      common/cscales_fixed_values/muR_ref_fixed,muF1_ref_fixed,
     &                            muF2_ref_fixed,QES_ref_fixed,muF_ref_fixed

c Values of the current scales squared. The information is partly
c redundant with that of common block /to_scale/
      double precision              muR2_current,muF12_current,
     &                              muF22_current,QES2_current
      common/cscales_current_values/muR2_current,muF12_current,
     &                              muF22_current,QES2_current

c Re-scale of the shower starting scale
      double precision             shower_scale_factor
      common/cshower_scale_factor/ shower_scale_factor
c
c     Collider
c
      integer                                        lpp(2)
      double precision    ebeam(2), xbk(2),q2fact(2)
      common/to_collider/ ebeam   , xbk   ,q2fact,   lpp
c
c     Rest frame in which the matrix-elements are evaluated (polarization).
c     Bit n of frame_id is set for each leg n listed in me_frame; see
c     mapid() and boost_to_me_frame() in boost_to_frame.f. The default
c     me_frame=[1,2] gives frame_id=6, which means "no boost".
c
      integer frame_id
      common/to_frame_me/frame_id
c
c     BW treatment
c      
      double precision    bwcutoff
      common/to_bwcutoff/ bwcutoff
c
c     kT/pT scheme for xqcut, clustering according to channel
c
      integer           ktscheme
      logical           chcluster,pdfwgt
      common/to_cluster/ktscheme,chcluster,pdfwgt

c
c     Shower MonteCarlo
c     
      character*10             shower_mc
      common /cMonteCarloType/ shower_mc

      logical                 mcatnlo_delta
      common /cMCatNLO_Delta/ mcatnlo_delta
c FxFx merging of W+ or top-pair production with MC@NLO-Delta or
c MC@NLO-rho.
      logical                  fxfx_delta
      common /c_fxfx_delta/ fxfx_delta
c MC@NLO-Delta with the scalar starting scale of MC@NLO for the shower
c of the H events. The weights do not change.
      logical                  delta_scalar_h
      common /c_delta_scalar_h/ delta_scalar_h
c Combination of the Sudakov factor of MC@NLO-Delta with the hardest
c emission. 0 none, 1 and 2 trial emissions of PYTHIA8, 2 with the
c transfer of weight from H to S events and 1 as a test of it, which
c leaves the events unchanged. 3 MC@NLO-rho: the first emission is made
c here, from two independent Poisson lists with the same rates.
      integer                  deltar_mode
      common /c_deltar_mode/ deltar_mode

c Settings of deltar_mode 1 and 2
c Fraction of the weight cancelled between H events and S events of
c opposite sign with a trial emission, and fraction of the remaining S
c weight that gets the resolution of the H event as shower start.
      double precision         deltar_strength
      common /c_deltar_strength/ deltar_strength
      double precision         deltar_cap
      common /c_deltar_cap/ deltar_cap
c Factor on the resolution of the trial emission.
      double precision         deltar_qfactor
      common /c_deltar_qfactor/ deltar_qfactor
c Number of trial emissions for each S event.
      integer                  deltar_trials
      common /c_deltar_trials/ deltar_trials
c Multiply the transfer by x (profile 0) or 2x/(1+x) (profile 1), with
c x=min(1,kT/Q) and Q the start of the shower of the S event.
      logical                  deltar_damping
      common /c_deltar_damping/ deltar_damping
      integer                  deltar_profile
      common /c_deltar_profile/ deltar_profile
c Leave out trial emissions which the shower can force at the threshold
c of a heavy quark.
      logical                  deltar_guard
      common /c_deltar_guard/ deltar_guard

c Settings of deltar_mode 3 (MC@NLO-rho)
c Resolution q0 in GeV (positive). Emissions below it are projected
c onto the Born process.
      double precision         deltar_qcut
      common /c_deltar_qcut/ deltar_qcut
c Bound r (at least 1) between the first-emission term and the real
c emission R, see deltar_kernel.
      double precision         deltar_ratio
      common /c_deltar_ratio/ deltar_ratio
c Factor (at least 1) on the density of the proposed emissions.
      double precision         deltar_density
      common /c_deltar_density/ deltar_density
c Running coupling and parton densities in the rate of the first
c emission.
      logical                  deltar_running
      common /c_deltar_running/ deltar_running
c First-emission term: 2 the positive MC@NLO subtraction term M, 1 the
c smaller of M and r R, 0 from R at small scales to M within the
c factor r of R at large ones.
      integer                  deltar_kernel
      common /c_deltar_kernel/ deltar_kernel
c Multiply the hard remainder F by the survival probability above its
c own scale.
      logical                  deltar_sudakov_remnant
      common /c_deltar_sudakov_remnant/ deltar_sudakov_remnant
c Apply the running coupling and densities also to the finite
c difference between real emission and first-emission term.
      logical                  deltar_run_hard
      common /c_deltar_run_hard/ deltar_run_hard
c Bound of the total rate at a proposed emission: 1 the density of the
c proposal, 2 twice this density (weights of both signs), 0 none.
      integer                  deltar_screen
      common /c_deltar_screen/ deltar_screen
c Regulator pt0 in GeV of the initial-state first emission, a factor
c q^2/(q^2+pt0^2). 0 for none.
      double precision         deltar_pt0
      common /c_deltar_pt0/ deltar_pt0
c The part removed by pt0 is kept as a real emission (.false.) or
c projected onto the Born process (.true.).
      logical                  deltar_project
      common /c_deltar_project/ deltar_project
c Keep the starting scale of each colour dipole if it is lower than
c the scale of the first emission.
      logical                  deltar_dipoles
      common /c_deltar_dipoles/ deltar_dipoles
c With deltar_running: evolve the ratio of the parton densities with
c the emission scale.
      logical                  deltar_pdf
      common /c_deltar_pdf/ deltar_pdf
c Ordering variable: 0 transverse momentum to the beam and Durham
c distance, 1 the evolution variable of PYTHIA8, 2 the same with the
c shower start of the hard remainder also bounded by the transverse
c momentum of the emitted parton.
      integer                  deltar_ordering
      common /c_deltar_ordering/ deltar_ordering
c Share the subtracted real emission between the radiation folds and
c the second list, a fraction g/(g+deltar_shared) on the list. 0 for
c none. The mean does not change.
      double precision         deltar_shared
      common /c_deltar_shared/ deltar_shared
c Compensate the hard remainder only by emissions below its scale and
c by the events without emission. Needs deltar_sudakov_remnant.
      logical                  deltar_ordered
      common /c_deltar_ordered/ deltar_ordered
c Project gluon emissions from massive final-state partons with a
c shower transverse momentum below this value (GeV) onto the Born
c process, 0 for none. Needs deltar_ordering 1 or 2.
      double precision         deltar_fsr_ptmin
      common /c_deltar_fsr_ptmin/ deltar_fsr_ptmin
c Extend the angular range of the initial-state map to all resolved
c emissions.
      logical                  deltar_isr_cover
      common /c_deltar_isr_cover/ deltar_isr_cover
c Restore the initial-state emissions removed by pt0 at their real
c momenta, with two survival factors. Needs pt0>0.
      logical                  deltar_isr_restore
      common /c_deltar_isr_restore/ deltar_isr_restore
c No first emission where the backward evolution of the shower is near
c or below a heavy-quark threshold. The real emission stays in the
c hard remainder.
      logical                  deltar_hf_guard
      common /c_deltar_hf_guard/ deltar_hf_guard
c Rate of the first emission with the Born scales for the coupling
c powers of the Born process and for the other parton density.
      logical                  deltar_born_scales
      common /c_deltar_born_scales/ deltar_born_scales
c Rate of the first emission with inputs of the shower: 0 none, 1 its
c coupling, 2 the evolution of its parton densities, 3 both. The hard
c process always uses the densities of the run card.
      integer                  deltar_evolution
      common /c_deltar_evolution/ deltar_evolution
c Ratio of parton densities in the rate of the first emission: 0 of
c the hard process, evolved, 1 of the shower for the emitting leg, 2
c in addition no ratio for the other leg.
      integer                  deltar_shower_pdf
      common /c_deltar_shower_pdf/ deltar_shower_pdf
c Profile of the restored initial-state emissions: 0 none, 1 a double
c logarithm of the distance to the lowest scale of the Born process, 2
c in addition its rapidity range. Needs deltar_isr_restore.
      integer                  deltar_isr_shape
      common /c_deltar_isr_shape/ deltar_isr_shape
c Shifted rank-one lattice instead of the product of the folds, with
c 32, 64, 128 or 256 points for the foldings 4 4 2, 4 4 4, 8 4 4 and
c 8 8 4 in (xi,y,phi).
      logical                  deltar_lattice
      common /c_deltar_lattice/ deltar_lattice
c Average the event weights over all assignments of the emissions to
c the two lists. Needs deltar_screen=1, deltar_sudakov_remnant and not
c deltar_ordered.
      logical                  deltar_label_average
      common /c_deltar_label_average/ deltar_label_average
c Centred collinear counterterms of the initial state: 0 none, 1 in
c the angle, 2 for the recoil across the jet cut, 3 both. The mean does
c not change. Needs deltar_kernel=2, deltar_shared=0, deltar_isr_cover
c and deltar_isr_shape=2.
      integer                  deltar_isr_control
      common /c_deltar_isr_control/ deltar_isr_control
c Start of the shower for events of the hard remainder: 0 scale of the
c FKS pair, 1 not above the smallest transverse momentum of the light
c partons with respect to the beams and to each other. It acts only on
c the scales in the event file, so that the grids do not depend on it.
      integer                  deltar_shower_start
      common /c_deltar_shower_start/ deltar_shower_start
c Jet cut in GeV on the final events before the unweighting (0 for
c none), and the part of the events to generate: 0 all, 1 real events
c above the cut, 2 real events below it, 3 events without emission, 4
c and 5 all events above and below the cut.
      double precision         deltar_outer_ptj
      common /c_deltar_outer_ptj/ deltar_outer_ptj
      integer                  deltar_outer_sample
      common /c_deltar_outer_sample/ deltar_outer_sample

c Born spreading of the Born contribution in S events
      logical                 born_spreading
      common /cBornSpreading/ born_spreading

c     Real-diagram integration channels, enabled only for 0 < x0 < 1
      double precision real_channels_x0
      common /c_real_channels_x0/ real_channels_x0

c
c     Reweight info
c
      double precision rw_Fscale_down, rw_Fscale_up, rw_Rscale_down, rw_Rscale_up
      integer          pdf_set_min, pdf_set_max
      logical          do_rwgt_scale, do_rwgt_pdf, store_rwgt_info
      common /to_rwgt/ rw_Fscale_down, rw_Fscale_up, rw_Rscale_down, rw_Rscale_up,
     &                 pdf_set_min, pdf_set_max,
     &                 do_rwgt_scale, do_rwgt_pdf, store_rwgt_info
c
c    For FO run (with lhe type of analysis
c
      double precision         FO_LHE_weight_ratio
      common /FO_ANALYSIS_LHW/ FO_LHE_weight_ratio
c
c
c
      double precision           ptmin4pdg(0:25),ptmax4pdg(0:25),mxxmin4pdg(0:25) 
      integer                    pdg_cut(0:25)
      logical                    mxxpart_antipart(1:25) 
      common/TO_PDG_SPECIFIC_CUT/ptmin4pdg,ptmax4pdg,mxxmin4pdg,
     &                          pdg_cut,
     &                           mxxpart_antipart

C stuff for alpha running in lepton collisions
      integer               alphascheme, nlep_run, nupq_run, ndnq_run, w_run
      common/to_alphascheme/alphascheme, nlep_run, nupq_run, ndnq_run, w_run

      logical             photons_from_lepton
      common /to_afromee/ photons_from_lepton

C  PDFs with beamstrahlung use specific initialisation/evaluation
      logical            has_bstrahl
      common /to_has_bs/ has_bstrahl

C
C     block for heavy ion beam
C
      integer nb_proton(2), nb_neutron(2)
      common/to_heavyion_pdg/ nb_proton, nb_neutron
      double precision mass_ion(2)
      common/to_heavyion_mass/mass_ion
C UPC parameter
      double precision RAI(2),xiAI(2)
      common /heavyion_upc_beams/ RAI, xiAI

c for biassed generation based on the particle flavours of the processes
      integer flavour_bias(0:2)
      common /c_flavour_bias/ flavour_bias
