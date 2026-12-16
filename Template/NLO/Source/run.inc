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
c only the seven settings below (modes 0 to 2 ignore them) and needs the
c forward-trial settings above at their defaults. Any combination of
c the seven is accepted; the defaults reproduce the earlier mode 3.
c Technical resolution q0 in GeV (positive); below it, Born projection.
      double precision      deltar_qcut
      common /c_deltar_qcut/ deltar_qcut
c Bound r (at least 1) on native MC coefficient over real or inverse.
c r = 1 takes the real emission itself as the first-emission kernel.
      double precision       deltar_ratio
      common /c_deltar_ratio/ deltar_ratio
c Factor (at least 1) on the default logarithmic proposal intensity.
      double precision         deltar_density
      common /c_deltar_density/ deltar_density
c Running alpha_s(q) in the first-emission law.
      logical                  deltar_running
      common /c_deltar_running/ deltar_running
c First-emission kernel: 0 guided by the real emission (bounded by
c deltar_ratio, the earlier default), 1 anchored to the positive native
c MC and bounded above by deltar_ratio times the real emission, 2 the
c same anchor without the upper bound (diagnostics only).
      integer                 deltar_kernel
      common /c_deltar_kernel/ deltar_kernel
c Also apply the first-emission survival to the hard complement.
      logical                          deltar_sudakov_remnant
      common /c_deltar_sudakov_remnant/ deltar_sudakov_remnant
c With deltar_running, also dress the hard part with the running
c coupling and PDF factor (earlier default). False dresses only the
c unitary hazard and keeps the finite hard difference at fixed scales.
      logical                   deltar_run_hard
      common /c_deltar_run_hard/ deltar_run_hard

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
