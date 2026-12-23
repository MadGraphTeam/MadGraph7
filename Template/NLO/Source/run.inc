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
c Opt in only for direct W+ or stable top-pair FxFx with Delta or mode 3.
      logical                 fxfx_delta
      common /c_fxfx_delta/ fxfx_delta
c Optional ordinary H shower start with unmodified Delta weights.
      logical                  delta_scalar_h
      common /c_delta_scalar_h/ delta_scalar_h

c Optional forward-trial transfer. See dev/notes/amcatnlo_deltar.
c deltar_mode 0 = off, 1 = Delta with DR1 diagnostics, 2 = transfer,
c 3 = first emission made by MG7 (see the settings further below).
c deltar_strength multiplies the marked opposite-sign share. The
c unmarked share can receive a ceiling with probability deltar_cap.
c deltar_qfactor scales the resolution before the lower cut is applied.
      integer              deltar_mode
      common /c_deltar_mode/ deltar_mode
      double precision         deltar_strength
      common /c_deltar_strength/ deltar_strength
      double precision    deltar_cap
      common /c_deltar_cap/ deltar_cap
      double precision    deltar_qfactor
      common /c_deltar_qfactor/ deltar_qfactor
      integer                deltar_trials
      common /c_deltar_trials/ deltar_trials
c Multiply both transfers by a profile of x=min(1,kT / S start).
      logical                 deltar_damping
      common /c_deltar_damping/ deltar_damping
c 0 linear x, 1 symmetric 2x/(1+x). Use the raw kT before the floor.
      integer                 deltar_profile
      common /c_deltar_profile/ deltar_profile
c Require the mark to clear the shower's forced-branching bound.
      logical                 deltar_guard
      common /c_deltar_guard/ deltar_guard
c deltar_mode 3 is another prescription: MG7 makes the first emission
c from two independent lists with a common matching Sudakov. It reads
c only the settings below (modes 0 to 2 ignore them) and needs
c the forward-trial settings above at their defaults. The checks
c on combined settings are documented next to the affected switches.
c The defaults of deltar_kernel (1),
c deltar_sudakov_remnant and deltar_run_hard are the benchmarked
c mode 3. The earlier experimental mode 3 needs kernel 0, no remnant
c survival and running on the hard difference, set explicitly.
c Technical resolution q0 in GeV (positive); below it, Born projection.
      double precision      deltar_qcut
      common /c_deltar_qcut/ deltar_qcut
c Bound r (at least 1) between the first-emission subtraction m and
c the real R: kernel 0 keeps m in [R/r, r R] (at r = 1 only kernel 0
c follows R), kernel 1 caps m at r R, and kernels 1 and 2 keep at
c most r m of R in the showered part.
      double precision       deltar_ratio
      common /c_deltar_ratio/ deltar_ratio
c Factor (at least 1) on the default logarithmic proposal intensity.
      double precision         deltar_density
      common /c_deltar_density/ deltar_density
c Running alpha_s(q) in the first-emission law.
      logical                  deltar_running
      common /c_deltar_running/ deltar_running
c First-emission kernel: 1 (default) anchored to the positive native
c MC and bounded above by deltar_ratio times the real emission, 0
c guided by the real emission within deltar_ratio (earlier mode 3),
c 2 the anchor of 1 without the upper bound.
c The Delta-r benchmark uses 2 with deltar_screen = 1.
      integer                 deltar_kernel
      common /c_deltar_kernel/ deltar_kernel
c .true. (default): also multiply the explicit real complement by the
c first-emission survival above its own scale. .false.: earlier mode 3.
      logical                          deltar_sudakov_remnant
      common /c_deltar_sudakov_remnant/ deltar_sudakov_remnant
c With deltar_running: .true. also dresses the finite difference of
c showered real and subtraction (the hard difference) of the radiative
c events with the running coupling and PDF factor (earlier mode 3).
c .false. (default) dresses only the unitary hazard and keeps the
c hard difference at the fixed-order scales.
      logical                   deltar_run_hard
      common /c_deltar_run_hard/ deltar_run_hard
c Screen of the per-site K/g: 1 positive and bounded (default),
c 2 also allows signed factors down to -1, 0 none (signed, unbounded,
c diagnostics only).
      integer                 deltar_screen
      common /c_deltar_screen/ deltar_screen
c Infrared regulator pt0 in GeV (at least 0, 0 = off) multiplying the
c ISR of the proposed showered part by q^2/(q^2+pt0^2).
      double precision     deltar_pt0
      common /c_deltar_pt0/ deltar_pt0
c With pt0 > 0: .false. keeps the screened real excess in the explicit
c complement (full first-order resolved R, default), .true.
c projects the excluded part onto the Born (cutoff power correction).
      logical                  deltar_project
      common /c_deltar_project/ deltar_project
c Additional native dipole caps (default); .false. uses only the
c common ceiling.
      logical                  deltar_dipoles
      common /c_deltar_dipoles/ deltar_dipoles
c With deltar_running, also evolve the incoming PDF ratios with the
c emission scale (default).
      logical              deltar_pdf
      common /c_deltar_pdf/ deltar_pdf
c Ordering variable of the first step: 0 beam pT and mass-aware Durham
c (default), 1 virtuality and momentum-sharing evolution pT.
c 2 keeps that ordering and additionally bounds the ISR hard
c complement start by the emitted parton's beam pT.
      integer                   deltar_ordering
      common /c_deltar_ordering/ deltar_ordering
c Sharing rho (at least 0, 0 = off): rho > 0 shares the subtracted
c real integral, without the bare hard complement, between ordinary
c radiation folds and the other independent Poisson list, a fraction
c g/(g+rho) on that list. Variance reduction at fixed physics.
      double precision        deltar_shared
      common /c_deltar_shared/ deltar_shared
c .true.: debit the hard complement only from emissions at or below
c its scale and from the empty event. Needs deltar_sudakov_remnant.
      logical                  deltar_ordered
      common /c_deltar_ordered/ deltar_ordered
c FSR resolution in GeV (at least 0, 0 = off): a positive value
c projects gluon radiation of massive final colour triplets with
c shower mass-corrected pTorig below it onto a passing Born (a
c resolution power variation). Needs deltar_ordering 1 or 2.
      double precision          deltar_fsr_ptmin
      common /c_deltar_fsr_ptmin/ deltar_fsr_ptmin
c Extend the asymmetric ISR angular range if the technical cutoff
c would remove radiation above the selected first-emission scale.
      logical                   deltar_isr_cover
      common /c_deltar_isr_cover/ deltar_isr_cover
c Keep the regulated ISR term at the real point with two survival
c factors. Needs pt0 > 0, survival on F and no ISR projection.
      logical                   deltar_isr_restore
      common /c_deltar_isr_restore/ deltar_isr_restore
c Keep resolved reals in F when a Born PDF is in the forced
c heavy-flavour region or the backward parent is below threshold.
      logical                   deltar_hf_guard
      common /c_deltar_hf_guard/ deltar_hf_guard
c With running on, use Born scales for the Born coupling powers
c and (with PDF evolution) spectator luminosities in the hazard.
      logical                   deltar_born_scales
      common /c_deltar_born_scales/ deltar_born_scales
c Optional shower inputs for the running factor. Bit 0 selects
c alpha_s, bit 1 the ISR PDF evolution between hard and shower
c scales. The hard cross section always uses the original PDFs.
      integer                   deltar_evolution
      common /c_deltar_evolution/ deltar_evolution
c Parton densities in the hazard of the first emission. 0 evolves
c the ratio of the hard set. 1 uses the ratio of the shower set at
c the emission scale on the emitting leg. 2 also removes the ratio
c of the hard set between mu_R and mu_B on the other legs.
      integer                   deltar_shower_pdf
      common /c_deltar_shower_pdf/ deltar_shower_pdf
c Shape only the restored ISR weight C and its ordered debit.
c 0 leaves C unchanged. 1 uses a local double logarithm of the
c distance to the Born floor. 2 also uses the available Born rapidity
c range. Both require deltar_isr_restore and equal one at and above
c deltar_pt0. Neither acts if the floor is at or above deltar_pt0.
      integer                   deltar_isr_shape
      common /c_deltar_isr_shape/ deltar_isr_shape
c MINT steps 1 and 2, shifted lattice with 32 to 256 sites.
c Folds 4 4 2, 4 4 4, 8 4 4 or 8 8 4 in (xi,y,phi).
c Needs MCSFoldCopies=1 and 32 grid intervals.
      logical                   deltar_lattice
      common /c_deltar_lattice/ deltar_lattice
c Average the event weights analytically over independent fair
c assignments of the pooled Poisson sites to the two lists. Keeps the
c mean, reduces label fluctuations. Needs deltar_screen=1,
c deltar_sudakov_remnant and not deltar_ordered.
      logical                   deltar_label_average
      common /c_deltar_label_average/ deltar_label_average
c Centred ISR collinear counterterms for variance reduction.
c Bit 0 uses the derivative of the regulated angular logarithm.
c Bit 1 uses recoil across the jet cut for massless coloured legs.
c 0 off (default), 1 angular, 2 recoil, 3 both. A nonzero value
c requires deltar_kernel=2, deltar_shared=0,
c deltar_isr_cover and deltar_isr_shape=2 (hence deltar_isr_restore).
      integer                   deltar_isr_control
      common /c_deltar_isr_control/ deltar_isr_control
c Optional outer partition of unmerged mode-3 event weights.
      double precision          deltar_outer_ptj
      common /c_deltar_outer_ptj/ deltar_outer_ptj
      integer                   deltar_outer_sample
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
