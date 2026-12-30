! MC@NLO-rho (deltar_mode=3): the first emission is generated here. At
! the Born of the current point, two independent Poisson lists of
! radiation sites are added to the folds X of the radiation integral.
! Their real and MC lines give the rate Gamma of the first emission,
! Eq. (7.18), and with it the weights of the S events, W and F.
! Equation numbers refer to version 1 of arXiv:2612.46139, see
! deltar_first.f90 for the formulae.
      module deltar_local
      use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
      use mint_module, only: max_fold,max_mint_folds,ndim,ifold,imode
      use deltar_first, only: proposal,split_real,combine_first,resolution,survival_above,
     $     ordered_debit,shower_ptorig,continuation_pt,restoration_profile
      use deltar_label, only: label_average
      use deltar_hard, only: hard_active
      implicit none
      private
      public local_setup,local_reset,local_site,local_born,local_draw,local_combine,
     $       enabled,naux,nfold,sites,local_emitter,site_limit,local_history,local_open,save_fx_outer
      logical :: enabled=.false.
! Folds of X, all sites (X, list 1, list 2) and the last site of each
! list, counted from the end of X.
      integer :: naux=0,nfold=0,ends(0:2),site_limit=max_mint_folds
! Integration volume and radiation variables of each site.
      double precision :: volume(max_fold),sites(3,max_fold)
! deposit: radiation measure carried by the Born lines. hard: upper
! scale of the first emission.
      double precision :: deposit,hard
      double precision,allocatable :: outer_born(:,:)
! Born leg that emits at a list site.
      integer :: local_emitter(max_fold)
! Result of the jet cut on the merged records (1 passes, 2 fails).
      integer :: fx_projected=0
      integer,allocatable :: fx_real(:,:)
! Proposal of the first emission for each Born leg.
      type(proposal),allocatable :: law(:)
! Coupling, parton densities and scales of the shower (deltar_shower.cc
! and its PYTHIA plugin). All scales are in GeV.
      interface
         integer(c_int) function mg7_deltar_init_inputs_v1(beams,heavy,scales) bind(C)
         use iso_c_binding
         real(c_double),intent(in) :: beams(2),heavy(2)
         real(c_double),intent(out) :: scales(5)
         end function
         integer(c_int) function mg7_deltar_alpha_v1(is_isr,q,value) bind(C)
         use iso_c_binding
         integer(c_int),value :: is_isr
         real(c_double),value :: q
         real(c_double),intent(out) :: value
         end function
         integer(c_int) function mg7_deltar_pdf_v1(beam,id,x,q,value) bind(C)
         use iso_c_binding
         integer(c_int),value :: beam,id
         real(c_double),value :: x,q
         real(c_double),intent(out) :: value
         end function
      end interface
      contains
      subroutine initialize_inputs()
      implicit none
      include 'run.inc'
      integer rc
      double precision scales(5),mcmass(21)
      if (deltar_evolution.lt.1.or.deltar_evolution.gt.3.or..not.deltar_running.or.deltar_ordering.eq.0)
     $    error stop 'deltar_evolution is 0 to 3 and needs deltar_running and deltar_ordering 1 or 2'
      if (btest(deltar_evolution,1).and..not.deltar_pdf)
     $    error stop 'deltar_evolution 2 or 3 needs deltar_pdf'
      if (any(lpp.ne.1)) error stop 'deltar_evolution needs proton beams'
      mcmass=0d0
      include 'MCmasses_PYTHIA8.inc'
      rc=mg7_deltar_init_inputs_v1(ebeam,mcmass(4:5),scales)
      if (rc.lt.0) error stop
     $    'deltar_evolution: set pythia8_path or DELTAR_PYTHIA8 to the PYTHIA of nlo_delta_options.rst, compile again'
      if (rc.ne.0.or..not.all(ieee_is_finite(scales)))
     $    error stop 'deltar_evolution: PYTHIA gives no shower inputs, see its messages above'
      if (deltar_qcut.lt.max(scales(2),scales(3))) error stop 'deltar_qcut is below the cutoff of the shower'
      if (btest(deltar_evolution,0).and.abs(scales(1)-deltar_pt0).gt.1d-10)
     $    error stop 'deltar_evolution 1 or 3: deltar_pt0 must be the pT0 of the ISR of the shower'
      if (abs(scales(4)-shower_floor([4,0])).gt.1d-10.or.abs(scales(5)-shower_floor([5,0])).gt.1d-10)
     $    error stop 'deltar_evolution: heavy-flavour thresholds differ from those of the shower'
      write(*,*) 'MC@NLO-rho: shower evolution, pT0, ISR and FSR cutoffs, heavy thresholds:',
     $    deltar_evolution,scales
      end subroutine

      double precision function shower_alpha(is_isr,q)
      implicit none
      logical,intent(in) :: is_isr
      double precision,intent(in) :: q
      integer rc
      rc=mg7_deltar_alpha_v1(merge(1,0,is_isr),q,shower_alpha)
      if (rc.ne.0) error stop 'deltar_evolution: invalid shower coupling'
      end function

      double precision function shower_pdf(beam,id,x,q)
      implicit none
      integer,intent(in) :: beam,id
      double precision,intent(in) :: x,q
      integer rc
      rc=mg7_deltar_pdf_v1(beam,merge(21,id,id.eq.0),x,q,shower_pdf)
      if (rc.ne.0) error stop 'deltar_evolution: invalid shower parton density'
      end function

! Largest number of sites for nx folds of X. The two lists together have
! the rest. Without enough space proposal%draw stops.
      subroutine reserve_sites(nx,lattice,limit)
      integer,intent(in) :: nx
      logical,intent(in) :: lattice
      integer,intent(out) :: limit
      if (nx.lt.1.or.nx.ge.max_mint_folds) error stop 'deltar_mode=3 does not support folding 8 8 8'
      limit=max_mint_folds
      if (lattice.and.nx.gt.32) limit=limit+nx
      if (limit.gt.max_fold) error stop 'deltar_lattice: too many sites'
      end subroutine reserve_sites

      subroutine local_setup(capacity,split,qed_matching)
      use mint_module, only: outer_active,outer_marker
      use iso_fortran_env, only: int32
      use fks_radiation_maps, only: set_isr_resolution
      use FKSParams,only: MCExplicitKLSum,FKSExplicitSum,MCVirtualInS,
     $     MCSubtractionAtFixedFlow,MCSFoldCopies,separate_flavour_configs,
     $     hard_law,hard_law_survival,hard_law_start
      use deltar_hard, only: hard_u,hard_phi,hard_ratio,hard_restore
      use mint_module, only: hard_marker
      implicit none
      include 'run.inc'
      include 'nexternal.inc'
      include 'cuts.inc'
      integer,intent(in) :: capacity,split
      logical,intent(in) :: qed_matching
      character*7 event_norm
      common /event_normalisation/event_norm
      if (.not.mcatnlo_delta.or.shower_mc.ne.'PYTHIA8'.or.any(lpp.ne.1).or.qed_matching.or.
     $    (ickkw.ne.0.and..not.(fxfx_delta.and.ickkw.eq.3)).or.
     $    any(nb_proton.ne.1).or.any(nb_neutron.ne.0))
     $    error stop 'deltar_mode=3 needs mcatnlo_delta, PYTHIA8, proton beams, QCD, no merging (except fxfx_delta)'
      if (store_rwgt_info.or.do_rwgt_scale.or.do_rwgt_pdf.or.
     $    event_norm.eq.'bias'.or.flavour_bias(2).ne.1)
     $    error stop 'deltar_mode=3 needs nominal weights: no reweighting, no bias'
      if (.not.ieee_is_finite(deltar_outer_ptj).or.deltar_outer_ptj.lt.0d0.or.
     $    deltar_outer_sample.lt.0.or.deltar_outer_sample.gt.5.or.
     $    (deltar_outer_ptj.eq.0d0.and.deltar_outer_sample.ne.0))
     $    error stop 'invalid deltar_outer_ptj or deltar_outer_sample'
      outer_active=deltar_outer_ptj.gt.0d0
      outer_marker=0
      if (outer_active) then
         if (.not.((ickkw.eq.0.and..not.fxfx_delta).or.(ickkw.eq.3.and.fxfx_delta)).or.
     $       .not.(ptj.gt.0d0.and.deltar_outer_ptj.ge.ptj)
     $       .or.(any(deltar_outer_sample.eq.[2,5]).and.deltar_outer_ptj.eq.ptj))
     $       error stop 'deltar_outer_ptj must not be below ptj, and must be above it for samples 2 and 5'
         if (fxfx_delta.and.(.not.any(deltar_outer_sample.eq.[0,4,5])))
     $       error stop 'fxfx_delta: deltar_outer_sample must be 0, 4 or 5'
         write(*,*) 'MC@NLO-rho: deltar_outer_ptj and deltar_outer_sample:',deltar_outer_ptj,deltar_outer_sample
! Sample 0 only marks the events. A selected sample has its own grids.
         if (deltar_outer_sample.ne.0) outer_marker=[merge(2,1,deltar_outer_sample.ge.4),deltar_outer_sample,
     $       maxjetflavor,
     $       transfer([ptj,deltar_outer_ptj,jetalgo,jetradius,etaj],[0_int32])]
         if (fxfx_delta.and.deltar_outer_sample.ne.0) outer_marker(1)=3
      endif
      if (.not.MCVirtualInS.or..not.FKSExplicitSum.or.
     $    .not.MCSubtractionAtFixedFlow.or.MCSFoldCopies.ne.1)
     $    error stop 'deltar_mode=3 needs MCVirtualInS, FKSExplicitSum, MCSubtractionAtFixedFlow and MCSFoldCopies=1'
      if (capacity.ne.1.or.split.ne.0.or.born_spreading.or.separate_flavour_configs)
     $    error stop 'deltar_mode=3 needs vector_size=1, combined ISR/FSR and flavours, no Born spreading'
      if (.not.all(ieee_is_finite([deltar_qcut,deltar_ratio,deltar_density])).or.
     $    deltar_qcut.le.0d0.or.deltar_ratio.lt.1d0.or.deltar_density.lt.1d0)
     $    error stop 'invalid deltar_qcut, deltar_ratio or deltar_density'
      if (deltar_kernel.lt.0.or.deltar_kernel.gt.2)
     $    error stop 'invalid deltar_kernel'
      if (deltar_screen.lt.0.or.deltar_screen.gt.2.or.deltar_ordering.lt.0.or.deltar_ordering.gt.2.or.
     $    .not.ieee_is_finite(deltar_pt0).or.deltar_pt0.lt.0d0)
     $    error stop 'invalid deltar_screen, deltar_ordering or deltar_pt0'
      if (.not.ieee_is_finite(deltar_shared).or.deltar_shared.lt.0d0)
     $    error stop 'invalid deltar_shared'
      if (deltar_ordered.and..not.deltar_sudakov_remnant)
     $    error stop 'deltar_ordered needs deltar_sudakov_remnant'
      if (.not.ieee_is_finite(deltar_fsr_ptmin).or.deltar_fsr_ptmin.lt.0d0.or.
     $    (deltar_fsr_ptmin.gt.0d0.and.deltar_ordering.eq.0))
     $    error stop 'deltar_fsr_ptmin must not be negative and needs deltar_ordering 1 or 2'
      if (deltar_isr_restore.and.(deltar_pt0.le.0d0.or.deltar_project.or..not.deltar_sudakov_remnant))
     $    error stop 'deltar_isr_restore needs deltar_pt0 > 0, deltar_sudakov_remnant and no deltar_project'
      if (deltar_isr_shape.lt.0.or.deltar_isr_shape.gt.2.or.
     $    (deltar_isr_shape.ne.0.and..not.deltar_isr_restore))
     $    error stop 'deltar_isr_shape is 0, 1 or 2 and needs deltar_isr_restore'
      if (deltar_label_average.and.(deltar_screen.ne.1.or.deltar_ordered.or..not.deltar_sudakov_remnant))
     $    error stop 'deltar_label_average needs deltar_screen 1, deltar_sudakov_remnant and no deltar_ordered'
      if (deltar_isr_control.lt.0.or.deltar_isr_control.gt.3)
     $    error stop 'invalid deltar_isr_control'
      if (deltar_isr_control.ne.0.and.(deltar_kernel.ne.2.or.deltar_shared.ne.0d0.or.
     $    .not.deltar_isr_cover.or.deltar_isr_shape.ne.2.or.any(lpp.ne.1)))
     $    error stop 'deltar_isr_control needs pp, kernel 2, isr_cover, isr_shape 2 and shared 0'
      if (deltar_shower_start.lt.0.or.deltar_shower_start.gt.1)
     $    error stop 'invalid deltar_shower_start'
      if (hard_law.ne.0) then
         if (ickkw.ne.0.or.fxfx_delta) error stop 'MCExplicitKLSum with deltar_mode=3 is for unmerged samples only'
         if (deltar_kernel.ne.2.or.deltar_screen.ne.1.or.deltar_ordering.ne.2.or..not.deltar_sudakov_remnant.or.
     $       .not.deltar_running)
     $       error stop 'MCExplicitKLSum needs deltar_ kernel 2, screen 1, ordering 2, running, sudakov_remnant'
         if (deltar_project.or.deltar_ordered.or.deltar_shared.ne.0d0.or.deltar_fsr_ptmin.ne.0d0.or.
     $       deltar_dipoles.or.deltar_born_scales.or.deltar_run_hard) error stop 'MCExplicitKLSum excludes '//
     $       'deltar_ project, ordered, shared, fsr_ptmin, dipoles, born_scales and run_hard'
      endif
      if (deltar_shower_pdf.lt.0.or.deltar_shower_pdf.gt.2) error stop 'deltar_shower_pdf must be 0, 1 or 2'
      if (deltar_shower_pdf.ne.0) then
         if (.not.deltar_running.or..not.deltar_pdf.or..not.btest(deltar_evolution,1).or.deltar_run_hard)
     $       error stop 'deltar_shower_pdf needs deltar_ running, pdf, evolution 2 or 3 and no run_hard'
         if (ickkw.ne.0.or.fxfx_delta.or.MCExplicitKLSum)
     $       error stop 'deltar_shower_pdf is for unmerged samples without MCExplicitKLSum only'
      endif
      hard_active=hard_law.ne.0.and.imode.ge.1
      hard_u=hard_law_survival
      hard_phi=hard_law_start
      hard_ratio=deltar_ratio
      hard_restore=deltar_isr_restore
      hard_marker=0
      if (hard_law.ne.0) hard_marker=[1,hard_law,hard_u,hard_phi]
      if (deltar_evolution.ne.0) call initialize_inputs()
      enabled=imode.ge.1
      call set_isr_resolution(merge(deltar_qcut,0d0,enabled.and.deltar_isr_cover))
      if (.not.allocated(law)) allocate(law(nexternal-1))
      naux=product(ifold(1:ndim))
      call reserve_sites(naux,enabled.and.deltar_lattice,site_limit)
      write(*,*) 'MC@NLO-rho settings:'
      write(*,*) '  qcut ratio density running:',deltar_qcut,deltar_ratio,deltar_density,deltar_running
      write(*,*) '  kernel sudakov_remnant run_hard:',deltar_kernel,deltar_sudakov_remnant,deltar_run_hard
      write(*,*) '  screen pt0 project dipoles pdf ordering:',
     $           deltar_screen,deltar_pt0,deltar_project,deltar_dipoles,deltar_pdf,deltar_ordering
      write(*,*) '  shared ordered fsr_ptmin:',deltar_shared,deltar_ordered,deltar_fsr_ptmin
      write(*,*) '  isr_cover isr_restore isr_shape isr_control:',
     $           deltar_isr_cover,deltar_isr_restore,deltar_isr_shape,deltar_isr_control
      write(*,*) '  hf_guard born_scales evolution shower_pdf:',
     $           deltar_hf_guard,deltar_born_scales,deltar_evolution,deltar_shower_pdf
      write(*,*) '  lattice label_average shower_start:',deltar_lattice,deltar_label_average,deltar_shower_start
      if (hard_law.ne.0) write(*,*) '  MCExplicitKLSum, hard_law_survival, hard_law_start:',.true.,hard_u,hard_phi
      end subroutine

! fxfx_delta: keep the result of the jet cut on the record of this
! sector, right after passcuts, before other calls change the scales.
! Sector 0 is the Born, which is common to all sites.
      subroutine save_fx_outer(sector,fold)
      include 'nFKSconfigs.inc'
      integer,intent(in) :: sector,fold
      integer fx_outer_result
      common /dr3_fx_outer/ fx_outer_result
      if (fx_outer_result.lt.1.or.fx_outer_result.gt.2) error stop 'fxfx_delta: missing cut result'
      if (sector.eq.0) then
         if (fx_projected.ne.0.and.fx_projected.ne.fx_outer_result) error stop 'fxfx_delta: inconsistent cut of the Born'
         fx_projected=fx_outer_result
      else
         if (sector.lt.1.or.sector.gt.fks_integrated.or.fold.lt.1.or.fold.gt.nfold)
     $      error stop 'fxfx_delta: invalid sector or site of the cut'
         if (.not.allocated(fx_real)) then
            allocate(fx_real(fks_integrated,max_fold))
            fx_real=0
         endif
         if (fx_real(sector,fold).ne.0.and.fx_real(sector,fold).ne.fx_outer_result)
     $      error stop 'fxfx_delta: inconsistent cut of the real record'
         fx_real(sector,fold)=fx_outer_result
      endif
      end subroutine save_fx_outer

      subroutine local_reset()
      use deltar_hard, only: hard_reset
      call hard_reset()
      fx_projected=0
      if (allocated(fx_real)) fx_real=0
      nfold=naux
      ends=0
      deposit=0d0
      hard=0d0
      local_emitter=0
      law=proposal()
      end subroutine

      subroutine local_site(f,vol,z)
      integer,intent(in) :: f
      double precision,intent(in) :: vol,z(3)
      if (f.gt.nfold) error stop 'deltar_mode=3: unknown radiation site'
      volume(f)=vol
      if (f.le.naux) sites(:,f)=z
      end subroutine

! fxfx_delta: the prefactor of the Born lines contains the FxFx weight
! db of the Born. It stays on the Born and on the virtual lines. Only the
! radiation measure enters z, the deposit of local_born.
      subroutine fxfx_deposit(isr,raw,db,flat,vol,weighted,z)
      logical,intent(in) :: isr
      double precision,intent(in) :: raw,db,flat,vol
      double precision,intent(inout) :: weighted,z
      double precision dz
      if (.not.all(ieee_is_finite([raw,db,flat,vol,weighted,z])).or.
     $    raw.lt.0d0.or.db.lt.0d0.or.db.gt.1d0.or.flat.le.0d0.or.vol.lt.0d0)
     $   error stop 'fxfx_delta: invalid prefactor of the Born'
      if (weighted.ne.raw*db) error stop 'fxfx_delta: inconsistent FxFx weight of the Born'
      if (raw.eq.0d0.or.db.eq.0d0) return
      if (weighted.le.0d0) error stop 'fxfx_delta: prefactor of the Born underflows'
      if (isr) then
         dz=vol
         weighted=flat*vol*db
      else
         dz=raw/flat
      endif
      z=z+dz
      if (.not.all(ieee_is_finite([z,dz,weighted])).or.dz.le.0d0.or.weighted.le.0d0)
     $   error stop 'fxfx_delta: degenerate radiation measure of the Born'
      end subroutine

! The Born lines of the folds carry a radiation Jacobian. Collect the
! common factor Z_X (deposit), such that their sum per flavour is Z_X
! times the Born b. Call this before the multichannel enhancement, which
! belongs to b, as does the luminosity.
      subroutine local_born(born,sector,f)
      use fks_radiation_maps, only: isr_stiny,isr_ctiny,fsr_stiny,fsr_ctiny,isr_angle_floor
      use fks_phase_space, only: fks_born_point,plain_born_measure
      implicit none
      include 'nexternal.inc'
      include 'nFKSconfigs.inc'
      include 'fks_info.inc'
      include 'run.inc'
      type(fks_born_point),intent(in) :: born
      integer,intent(in) :: sector,f
      double precision f_b,f_nb,sym,born_sym,deg,flat,casimir,c,pt,pi
      double precision raw_b,db
      common /c_fxfx_delta_born/ raw_b,db
      integer ngluons,nquarks(-6:6),nphotons,i,r,rep
      common /factor_nbody/ f_b,f_nb
      common /numberofparticles/ sym,born_sym,deg,ngluons,nquarks,nphotons
      if (.not.born%event_projection) error stop 'deltar_mode=3 needs event projection'
      if (fxfx_delta) then
         if (raw_b.eq.0d0.or.db.eq.0d0) then
            if (f_b.ne.0d0) error stop 'fxfx_delta: nonzero prefactor for zero Born'
            return
         endif
      elseif (f_b.le.0d0) then
         return
      endif
      flat=plain_born_measure(born)*born_sym
      if (.not.(flat.gt.0d0)) error stop 'deltar_mode=3: invalid measure of the Born'
! ISR: the radiation map of a Born that passes the cuts integrates to the
! volume left by its cutoffs. Spread the Born uniformly over the unit
! cube instead. FSR: the limits of the map can depend on the radiation.
! Keep its normalised Jacobian (compute_prefactors_nbody divides by the
! cutoff factor). The subtracted terms keep their Jacobians in both.
      if (fxfx_delta) then
         if (fks_j_d(sector).le.nincoming) flat=flat*(1d0-isr_stiny)*(1d0-isr_ctiny)
         call fxfx_deposit(fks_j_d(sector).le.nincoming,raw_b,db,flat,volume(f),f_b,deposit)
      else
         if (fks_j_d(sector).le.nincoming) then
            flat=flat*(1d0-isr_stiny)*(1d0-isr_ctiny)
            f_b=flat*volume(f)
         endif
         deposit=deposit+f_b/flat
      endif
      if (hard.gt.0d0) return
! First fold with a valid Born. The driver checks that all folds have
! the same one. Keep its momenta for the jet cut on the S events.
      if (deltar_outer_sample.ge.4) outer_born=born%p
! Upper scale of the first emission: the partonic energy, or the lowest
! pT of a massless coloured parton of the Born.
      hard=born%sqrtshat
      pi=4d0*atan(1d0)
      casimir=0d0
      do i=1,nexternal-1
         r=merge(i,i+1,i.lt.fks_i_d(sector))
         rep=abs(particle_type_d(sector,r))
         if (rep.ne.3.and.rep.ne.8) cycle
         c=merge(3d0,4d0/3,rep.eq.8)
         if (i.gt.nincoming.and.born%mass(i).gt.0d0)
     $        law(i)%mass_angle=(0.5d0*born%mass(i)/born%p(0,i))**2
         casimir=casimir+c
! One Poisson process per coloured leg of the Born. Its sites serve all
! flavour changes and FKS sectors of this leg.
         law(i)%length=log(born%sqrtshat/deltar_qcut)
         law(i)%evolution_order=deltar_ordering.ne.0
         law(i)%beam_log=tiny(1d0)
         if (i.le.nincoming) law(i)%beam_log=max(tiny(1d0),-log(born%xbjrk(i)))
         if (i.le.nincoming.and.deltar_running) law(i)%beam_band=5d0/born%sqrtshat
         law(i)%xi_min=merge(isr_stiny,fsr_stiny,i.le.nincoming)
         law(i)%angle_min=fsr_ctiny
         if (i.le.nincoming) law(i)%angle_min=isr_angle_floor(born%shat,born%xbjrk(i))
         law(i)%coefficient=deltar_density*4d0*c*0.4d0/pi
         if (i.gt.nincoming.and.born%mass(i).eq.0d0) then
            pt=norm2(born%p(1:2,i))
            hard=min(hard,max(pt,deltar_qcut))
         endif
      enddo
      hard=hard*shower_scale_factor
      if (.not.(hard.gt.0d0).or.casimir.le.0d0)
     $   error stop 'deltar_mode=3: the Born has no coloured leg or no hard scale'
      end subroutine

      subroutine local_draw()
      double precision,external :: ran2
      integer l,n,leg
      do l=1,2
         do leg=1,size(law)
            if (law(leg)%coefficient.le.0d0) cycle
            call law(leg)%draw(ran2,sites(:,nfold+1:site_limit),n)
            local_emitter(nfold+1:nfold+n)=leg
            nfold=nfold+n
         enddo
         ends(l)=nfold-naux
      enddo
      end subroutine

! Below this scale the shower forces the branching of a heavy flavour of
! the beam: SimpleSpaceShower::forcedBranchingPTmax of PYTHIA with the
! masses written to the event file. The shower keeps this region.
      double precision function backward_threshold(id)
      integer,intent(in) :: id
      double precision mcmass(21)
      mcmass=0d0
      include 'MCmasses_PYTHIA8.inc'
      backward_threshold=0d0
      if (abs(id).eq.4) backward_threshold=max(1.2d0,mcmass(4))
      if (abs(id).eq.5) backward_threshold=max(4d0,mcmass(5))
      end function

      double precision function shower_floor(incoming)
      integer,intent(in) :: incoming(2)
      shower_floor=sqrt(2d0)*max(backward_threshold(incoming(1)),backward_threshold(incoming(2)))
      end function

! Ratio of the parton densities at the scale q of the emission,
!    [f_R(x_R,q)/f_R(x_R,mu_R)] [f_B(x_B,mu_B)/f_B(x_B,q)],
! for the beam that emits, part of Eq. (7.21). With deltar_evolution 2
! or 3 all four densities are those of the shower, otherwise those of
! the hard process. The ratio is one if a density is not positive.
      double precision function evolution(beam,q,ir,jr,ib,jb)
      use weight_lines, only: bjx,parton_pdg,parton_pdg_uborn,scales2
      implicit none
      include 'run.inc'
      integer,intent(in) :: beam,ir,jr,ib,jb
      double precision,intent(in) :: q
      integer fr,fb
      double precision xr,xb,real_fix,real_run,born_fix,born_run
      double precision,external :: pdg2pdf
      evolution=1d0
      fr=parton_pdg(beam,jr,ir)
      fb=parton_pdg_uborn(beam,jb,ib)
      if (fr.eq.21) fr=0
      if (fb.eq.21) fb=0
      xr=bjx(beam,ir)
      xb=bjx(beam,ib)
      if (btest(deltar_evolution,1)) then
         real_fix=shower_pdf(beam,fr,xr,sqrt(scales2(3,ir)))
         real_run=shower_pdf(beam,fr,xr,q)
         born_fix=shower_pdf(beam,fb,xb,sqrt(scales2(3,ib)))
         born_run=shower_pdf(beam,fb,xb,q)
      else
         real_fix=pdg2pdf(lpp(beam),fr,beam,xr,sqrt(scales2(3,ir)))
         real_run=pdg2pdf(lpp(beam),fr,beam,xr,max(2d0,q))
         born_fix=pdg2pdf(lpp(beam),fb,beam,xb,sqrt(scales2(3,ib)))
         born_run=pdg2pdf(lpp(beam),fb,beam,xb,max(2d0,q))
      endif
      if (min(real_fix,real_run,born_fix,born_run).gt.0d0)
     $     evolution=(real_run/real_fix)*(born_fix/born_run)
      if (.not.ieee_is_finite(evolution)) error stop 'deltar_pdf: invalid ratio of parton densities'
      end function

! deltar_shower_pdf: replace the ratio of the hard set H in the emission
! rate, f_H(x_R,mu_R)/f_H(x_B,mu_B), by that of the shower set S,
! f_S(x_R,q)/f_S(x_B,q), on the leg that emits. With deltar_shower_pdf=2
! the ratio of H is also removed on the other leg, as in the shower.
! Return the factor on the rate. As in PYTHIA, x*f_S(x_B,q) is at least
! 1d-10. defined is false if S has no density of the real parton or if a
! density of H is not positive.
      double precision function shower_ratio(beam,q,ir,jr,ib,jb,defined)
      use weight_lines, only: bjx,parton_pdg,parton_pdg_uborn,scales2
      implicit none
      include 'nexternal.inc'
      include 'run.inc'
      integer,intent(in) :: beam,ir,jr,ib,jb
      double precision,intent(in) :: q
      logical,intent(out) :: defined
      integer k,fr,fb
      double precision xr,xb,hr,hb,sr,sb
      double precision,external :: pdg2pdf
      shower_ratio=1d0
      defined=.false.
      do k=1,nincoming
         if (k.ne.beam.and.deltar_shower_pdf.lt.2) cycle
         fr=parton_pdg(k,jr,ir)
         fb=parton_pdg_uborn(k,jb,ib)
         if (fr.eq.21) fr=0
         if (fb.eq.21) fb=0
         if (k.ne.beam.and.fr.ne.fb) error stop 'deltar_shower_pdf: flavour of the spectator changes'
         xr=bjx(k,ir)
         xb=bjx(k,ib)
         hr=pdg2pdf(lpp(k),fr,k,xr,sqrt(scales2(3,ir)))
         hb=pdg2pdf(lpp(k),fb,k,xb,sqrt(scales2(3,ib)))
         if (min(hr,hb).le.0d0) return
         shower_ratio=shower_ratio*(hb/hr)
         if (k.ne.beam) cycle
         sr=shower_pdf(k,fr,xr,q)
         sb=shower_pdf(k,fb,xb,q)
         if (sr.le.0d0) return
         shower_ratio=shower_ratio*(sr/max(sb,1d-10/xb))
      enddo
      defined=.true.
      if (.not.(ieee_is_finite(shower_ratio).and.shower_ratio.gt.0d0))
     $    error stop 'deltar_shower_pdf: invalid ratio of parton densities'
      end function

! deltar_born_scales: evaluate the densities of the beams that do not
! emit at the factorisation scale of the Born. This option is not in the
! publication.
      double precision function spectator_factor(beam,ir,jr,ib)
      use weight_lines, only: bjx,parton_pdg,scales2
      implicit none
      include 'run.inc'
      integer,intent(in) :: beam,ir,jr,ib
      integer k,id
      double precision mur,mub,x,fr,fb
      double precision,external :: pdg2pdf
      spectator_factor=1d0
      mur=sqrt(scales2(3,ir))
      mub=sqrt(scales2(3,ib))
      if (mur.eq.mub) return
      do k=1,2
         if (k.eq.beam) cycle
         id=parton_pdg(k,jr,ir)
         if (id.eq.21) id=0
         x=bjx(k,ir)
         fr=pdg2pdf(lpp(k),id,k,x,mur)
         fb=pdg2pdf(lpp(k),id,k,x,mub)
         if (min(fr,fb).gt.0d0) spectator_factor=spectator_factor*fb/fr
      enddo
      end function

! Profile psi of the restored ISR term, Eq. (7.33), as in local_combine.
      double precision function local_profile(q,q0,ids,energy)
      implicit none
      include 'run.inc'
      double precision,intent(in) :: q,q0,energy
      integer,intent(in) :: ids(2)
      double precision alpha
      double precision,external :: alphas
      local_profile=1d0
      if (deltar_isr_shape.eq.0.or.q.ge.deltar_pt0) return
      if (btest(deltar_evolution,0)) then
         alpha=shower_alpha(.true.,deltar_pt0)
      else
         alpha=alphas(max(2d0,hypot(deltar_pt0,deltar_pt0)))
      endif
      local_profile=restoration_profile(q,q0,deltar_pt0,alpha,ids,energy,deltar_isr_shape)
      end function

! MCExplicitKLSum: are the histories of this real point needed? Not if
! its sector contributes nothing. At a list site they enter only the part
! that continues from the scale of the first emission.
      logical function local_open(owner,fold,first,born)
      use weight_lines, only: icontr,itype,native_ids,wgt,H_event,momenta
      use deltar_hard, only: hard_phi
      implicit none
      include 'nexternal.inc'
      include 'nFKSconfigs.inc'
      include 'fks_info.inc'
      include 'run.inc'
      integer,intent(in) :: owner,fold,first
      logical,intent(in) :: born
      integer i
      logical real_row,mc_row
      real_row=.false.
      mc_row=.false.
      local_open=.false.
      do i=first,icontr
         if (.not.H_event(i).or.native_ids(3,i).ne.0) cycle
         if (all(wgt(:,i).eq.0d0)) cycle
         if (itype(i).eq.1) then
            real_row=.true.
            if (fold.gt.naux) then
               if (resolution(momenta(:,:,i),fks_i_d(owner),fks_j_d(owner),deltar_ordering).le.deltar_qcut) return
            endif
         else
            mc_row=.true.
         endif
      enddo
      local_open=real_row
      if (fold.gt.naux) local_open=real_row.and.mc_row.and.born.and.hard_phi.ne.1
      end function

! MCExplicitKLSum: record one history of the real point, before its MC
! counterterm is evaluated. The other sectors need its resolution scale
! and limits, the reference survival, the colours and the shower start.
      subroutine local_history(ihist,sector,i_outer,j_outer,own,p,p_projected,born,endpoint,weight,flow,needed)
      use deltar_hard, only: hard_row,hard_append,reference_survival,hard_u,hard_phi
      use mc_native_context, only: history_permutations,history_flavours
      use fks_phase_space_data, only: xi_i_fks_ev,y_ij_fks_ev,xbjrk_cnt,xbjrk_ev,
     $     initial_recoil_leg
      implicit none
      include 'nexternal.inc'
      include 'nFKSconfigs.inc'
      include 'genps.inc'
      include 'orders.inc'
      include 'fks_info.inc'
      include 'run.inc'
      integer,intent(in) :: ihist,sector,i_outer,j_outer,flow
! born: the Born passes the cuts. endpoint: it has a soft limit.
! weight: Born matrix element of this history.
      logical,intent(in) :: own,born,endpoint
      double precision,intent(in) :: p(0:3,nexternal),p_projected(0:3,nexternal),weight
      logical,intent(out) :: needed
      integer idup_d(fks_configs,nexternal,maxproc)
      common /c_leshouche_idup_d/ idup_d
      integer i,j,k,f,n,t,id(2),jpart(7,-nexternal+3:2*nexternal-3),quarks,gluons
      double precision energy,muf,back,lumi,pdf(2),x_born(2)
      double precision,external :: fks_Sij,pdg2pdf
      type(hard_row) :: y
      i=fks_i_d(sector)
      j=fks_j_d(sector)
      if (.not.split_type_d(sector,qcd_pos)) error stop 'MCExplicitKLSum: QCD splittings only'
      y%ihist=ihist
      y%flow=abs(flow)
      y%i=i_outer
      y%j=j_outer
      y%isr=j.le.nincoming
      y%born=born
      y%endpoint=endpoint
      x_born=xbjrk_cnt(:,0)
      if (.not.endpoint) then
! With final-state recoil the beams of the Born are those of the real
! emission. With initial-state recoil only a Born that fails the cuts can
! have no soft limit. It has no counterterm.
         if (born.and.(y%isr.or.initial_recoil_leg.gt.0))
     $      error stop 'MCExplicitKLSum: initial-state history without soft limit'
         x_born=xbjrk_ev
      endif
      y%s=fks_Sij(p,i,j,xi_i_fks_ev,y_ij_fks_ev)
      y%q=resolution(p,i,j,deltar_ordering)
      y%start(1)=max(deltar_qcut,continuation_pt(p,i,j,deltar_ordering,.false.,y%q))
      y%start(2)=max(deltar_qcut,continuation_pt(p,i,j,deltar_ordering,.true.,y%q))
      y%rho=1d0
      if (y%isr.and.deltar_pt0.gt.0d0) y%rho=(y%q/hypot(y%q,deltar_pt0))**2
      call fill_icolor_H(abs(flow),jpart,.false.)
      do k=1,nexternal
         y%colours(:,history_permutations(k,ihist))=jpart(4:5,k)
      enddo
      energy=2d0*sqrt(p_projected(0,1)*p_projected(0,2))
! Colour charges of the Born.
      quarks=0
      gluons=0
      do k=1,nexternal
         if (k.eq.i) cycle
         t=abs(particle_type_d(sector,k))
         if (k.eq.j) then
            f=abs(particle_type_d(sector,i))
            if (f.eq.3) t=merge(8,3,t.eq.3)
         endif
         quarks=quarks+merge(1,0,t.eq.3)
         gluons=gluons+merge(1,0,t.eq.8)
      enddo
      y%u=reference_survival(y%q,energy,quarks,gluons)
      muf=sqrt(q2fact(1))
      do f=1,maxproc
         n=history_flavours(f,ihist)
         y%exists(f)=n.gt.0
         y%positive(f)=.false.
         y%open(f)=.false.
         y%q0(f)=deltar_qcut
         y%psi(f)=1d0
         y%m(f)=0d0
         if (n.le.0.or..not.born) cycle
         do k=1,2
            id(k)=idup_d(sector,k,n)
            if (HAS_PHYSICAL_FKS_CLASSES) then
               id(k)=BORN_PDG_TYPE_D(sector,k)
            elseif (k.eq.j) then
! The incoming parton of the Born: a gluon if both daughters are
! (anti)quarks of one flavour, otherwise the fermion line continues.
               t=idup_d(sector,i,n)
               if (abs(t).ne.21) id(k)=merge(21,-t,abs(t).eq.abs(id(k)))
            endif
            pdf(k)=pdg2pdf(lpp(k),merge(0,id(k),id(k).eq.21),k,x_born(k),muf)
         enddo
         lumi=pdf(1)*pdf(2)
         y%positive(f)=lumi*weight.gt.0d0
         y%q0(f)=max(deltar_qcut,shower_floor(id))
         y%open(f)=.true.
         if (deltar_hf_guard) then
            back=0d0
            if (y%isr) back=backward_threshold(idup_d(sector,j,n))
            y%open(f)=muf.gt.shower_floor(id).and.y%q.ge.back
         endif
         if (y%isr) y%psi(f)=local_profile(y%q,y%q0(f),id,energy)
      enddo
      call hard_append(y,own)
! The counterterm is needed for the reference and for the start only.
      needed=born.and.endpoint.and.y%q.gt.deltar_qcut.and.(hard_u.ne.0.or.hard_phi.ne.1)
      end subroutine

      subroutine local_combine(history_flavours)
      use weight_lines
      use FKSParams,only: MCExplicitKLSum
      use deltar_hard, only: hard_unit,hard_counterterm,cell_of
      implicit none
      integer,intent(in) :: history_flavours(:,:)
      include 'nexternal.inc'
      include 'genps.inc'
      include 'nFKSconfigs.inc'
      include 'fks_info.inc'
      include 'run.inc'
      integer iproc_save(fks_configs),eto(maxproc,fks_configs),
     $     etoi(maxproc,fks_configs),maxproc_found
      common/cproc_combination/iproc_save,eto,etoi,maxproc_found
      integer i,j,s,f,ib,is,f0,s0,a,na,p,ny,js,nr,leg,lo,hi,edge(0:nexternal-1)
      integer jb,nrow,idx,emitter,radiated
      type(ordered_debit) :: ordered
      double precision fx1,fx2,half_diff,pt0
      double precision v1,v2,credit,pdf_factor
      logical no_history,defined
      logical,allocatable :: unavailable(:)
      double precision,allocatable :: projected(:)
      integer,allocatable :: leader(:,:),sec(:),row(:)
      double precision,allocatable :: rw(:,:,:),mc(:,:,:),q(:,:),ratio(:,:),born(:),nlo(:)
      double precision,allocatable :: radiative(:,:),hazard(:,:),strength(:,:),t(:,:)
      double precision,allocatable :: r(:),m(:),res(:),fac(:),k(:),y(:),fin(:)
      double precision reference,norm,signed_w,base,w0,flat,alpha,pi,local_q,q0
      double precision,external :: alphas
! deltar_shared > 0: rmc = R - C and fsite = F of each fold or site, per
! flavour of the Born and radiating leg.
      logical share
      integer lg,lst
      double precision shared(2),shift,moved,gl,balance,u
      double precision,allocatable :: rmc(:,:,:),fsite(:,:,:)
! deltar_label_average: real rows of X (scale, F, restored C, row, fold)
! and the estimate of deltar_shared at each site.
      logical average_labels
      integer nx
      integer,allocatable :: xa(:),xf(:)
      double precision,allocatable :: xcut(:),xraw(:),xres(:),xfin(:),sig(:)
! MCExplicitKLSum: one unit per real row of a sector that takes part.
      type(hard_unit),allocatable :: units(:)
      integer nunit,unit0
      double precision gval

      if (icontr.eq.0) return
      pi=4d0*atan(1d0)
      nr=maxproc_found
      ny=nfold-naux
      share=deltar_shared.gt.0d0
      average_labels=deltar_label_average
      moved=0d0
      if (share) then
         allocate(rmc(nr,nexternal-1,nfold),fsite(nr,nexternal-1,nfold))
         rmc=0d0
         fsite=0d0
      endif
      allocate(leader(fks_configs,nfold),q(fks_configs,nfold),ratio(fks_configs,nfold))
! Largest number of flavours of any sector. A sector whose cuts fail has
! rows of zeros.
      nrow=maxval(iproc_save(1:fks_integrated))
      allocate(rw(nrow,fks_configs,nfold),mc(nrow,fks_configs,nfold))
      allocate(born(nr),nlo(nr))
      rw=0d0
      mc=0d0
      q=0d0
      ratio=1d0
      born=0d0
      nlo=0d0
      leader=0
      is=0
      reference=0d0
      norm=0d0
      if (allocated(first_scale)) deallocate(first_scale)
      allocate(first_scale(icontr))
      first_scale=0d0
      first_aux=naux
      if (allocated(first_kind)) deallocate(first_kind,first_term,first_cell)
      allocate(first_kind(icontr),first_term(icontr),first_cell(icontr))
      first_kind=0
      first_term=0
      first_cell=0
      nunit=0
      unit0=0
      if (hard_active) allocate(units(nrow*fks_integrated*nfold))
! Collect the lines of the point. rw and mc are the real emission R and
! the MC counterterm M per flavour, sector and site, leader the line that
! carries the event of this sector and site. born and nlo are the Born B
! and the NLO weight per flavour of the Born, from the folds X only.
      do i=1,icontr
         f=ifold_cnt(i)
         s=nFKS(i)
         if (MCExplicitKLSum.and.native_ids(3,i).gt.0) then
            s=event_owner(i)
            if (s.lt.1.or.s.gt.fks_integrated.or.f.lt.1.or.f.gt.nfold)
     $           error stop 'MCExplicitKLSum: invalid sector of a history'
            if (.not.H_event(i).or..not.any(itype(i).eq.[8,9,10,13]))
     $           error stop 'MCExplicitKLSum: unexpected line of a history'
            do j=1,niproc(i)
               if (parton_iproc(j,i).eq.0d0) cycle
               js=event_flavour(i,j,history_flavours)
               if (js.lt.1.or.js.gt.iproc_save(s)) error stop 'MCExplicitKLSum: invalid flavour'
! The emission rate is that of the sector itself. The other histories
! enter the hard term only.
               call hard_counterterm(s,f,native_ids(3,i),js,-parton_iproc(j,i))
            enddo
            cycle
         endif
         if (f.lt.1.or.f.gt.nfold.or.niproc(i).ne.iproc_save(s))
     $        error stop 'deltar_mode=3: invalid sector or flavour map'
         if (fxfx_delta) then
            if (f.gt.naux.and..not.H_event(i)) error stop 'fxfx_delta: unexpected S line at a radiation site'
            if (H_event(i).and.event_owner(i).ne.s) error stop 'fxfx_delta: wrong sector of an H line'
         endif
         if (itype(i).eq.11.or.itype(i).eq.14)
     $        error stop 'deltar_mode=3: unexpected damped real or separate virtual line'
         if (f.le.naux) then
            reference=reference+wgts(1,i)
            norm=norm+abs(wgts(1,i))
            if (itype(i).eq.2.and.is.eq.0) is=i
            do j=1,niproc(i)
               js=eto(j,s)
               if (js.lt.1.or.js.gt.nr) error stop 'deltar_mode=3: no flavour of the Born'
               nlo(js)=nlo(js)+parton_iproc(j,i)
               if (itype(i).eq.2) born(js)=born(js)+parton_iproc(j,i)
            enddo
         endif
! deltar_shared: the FKS-subtracted real emission of every fold and site.
! The MC lines (12 and 13) and the G lines (4-6 and 8-10) of S and H are
! equal and opposite for unmerged samples, but not for FxFx.
         if (share) then
            select case (itype(i))
            case (1,4,5,6,8,9,10,12,13)
               lg=min(fks_i_d(s),fks_j_d(s))
               do j=1,niproc(i)
                  js=eto(j,s)
                  if (js.lt.1.or.js.gt.nr) error stop 'deltar_mode=3: no flavour of the Born'
                  rmc(js,lg,f)=rmc(js,lg,f)+parton_iproc(j,i)
               enddo
            end select
         endif
         if (.not.H_event(i)) cycle
         select case (itype(i))
         case (1)
            if (leader(s,f).eq.0) then
               leader(s,f)=i
               local_q=resolution(momenta(:,:,i),fks_i_d(s),fks_j_d(s),deltar_ordering)
               q(s,f)=local_q
! The folds X carry the events F (kind 2), the sites W (kind 1). The
! scale of the shower does not change q.
               first_scale(i)=max(deltar_qcut,continuation_pt(momenta(:,:,i),fks_i_d(s),fks_j_d(s),
     $              deltar_ordering,f.le.naux,local_q))
               first_kind(i)=merge(2,1,f.le.naux)
               if (deltar_running.and.local_q.gt.deltar_qcut) then
                  alpha=g_strong(i)**2/(4d0*pi)
                  if (alpha.le.0d0) error stop 'deltar_mode=3: invalid strong coupling'
                  pt0=merge(deltar_pt0,0d0,fks_j_d(s).le.nincoming)
                  if (btest(deltar_evolution,0)) then
                     ratio(s,f)=shower_alpha(fks_j_d(s).le.nincoming,local_q)/alpha
                  else
                     ratio(s,f)=alphas(max(2d0,hypot(local_q,pt0)))/alpha
                  endif
               endif
            endif
            rw(1:niproc(i),s,f)=rw(1:niproc(i),s,f)+parton_iproc(1:niproc(i),i)
         case (8,9,10,13)
            mc(1:niproc(i),s,f)=mc(1:niproc(i),s,f)-parton_iproc(1:niproc(i),i)
         case default
            error stop 'deltar_mode=3: unknown type of an H line'
         end select
      enddo
      if (norm.gt.0d0.and.abs(reference-sum(nlo)).gt.1d-9*norm)
     $    error stop 'deltar_mode=3: incomplete NLO sum'
      if (is.ne.0) then
         if (deposit.le.0d0.or.niproc(is).ne.nr) error stop 'deltar_mode=3: invalid Born line'
         s0=nFKS(is)
         f0=ifold_cnt(is)
         deltar_scale_owner=[s0,f0]
         first_scale(is)=deltar_qcut
         if (allocated(deltar_ceiling)) deallocate(deltar_ceiling)
         allocate(deltar_ceiling(nr))
         do ib=1,nr
            jb=etoi(ib,s0)
            if (jb.lt.1.or.jb.gt.niproc(is)) error stop 'deltar_mode=3: invalid flavour index'
            deltar_ceiling(ib)=max(deltar_qcut,shower_floor(parton_pdg_uborn(1:2,jb,is)))
         enddo
      endif

! The input is complete. From here on the lines hold the event weights:
! the leaders (type 1) those of W and F, line is (type 2) that of S0.
      do i=1,icontr
         unwgt(1:niproc(i),i)=0d0
         group_start(i)=i
         group_members(i)=i
         group_size(i)=1
      enddo
      do ib=1,nr
         na=0
         do s=1,fks_integrated
            na=na+count(eto(1:iproc_save(s),s).eq.ib)
         enddo
         allocate(sec(na),row(na),r(na),m(na),res(na),fac(na),k(na),y(na),fin(na))
         allocate(unavailable(na),projected(na))
         if (average_labels) then
            allocate(xa(na*naux),xf(na*naux),xcut(na*naux),xraw(na*naux),xres(na*naux),xfin(na*naux),sig(ny))
            nx=0
            sig=0d0
         endif
         allocate(radiative(na,ny),hazard(na,ny),strength(na,ny),t(na,ny))
         a=0
         edge(0)=0
         do leg=1,nexternal-1
            do s=1,fks_integrated
               if (min(fks_i_d(s),fks_j_d(s)).ne.leg) cycle
               do j=1,iproc_save(s)
                  if (eto(j,s).ne.ib) cycle
                  a=a+1
                  sec(a)=s
                  row(a)=j
               enddo
            enddo
            edge(leg)=a
         enddo
         if (a.ne.na) error stop 'deltar_mode=3: FKS sector without a leg'
         q0=deltar_qcut
         no_history=.false.
         if (is.ne.0) then
            q0=deltar_ceiling(ib)
            jb=etoi(ib,s0)
            if (deltar_hf_guard) no_history=sqrt(scales2(3,is)).le.shower_floor(parton_pdg_uborn(1:2,jb,is))
         endif
         base=nlo(ib)
         half_diff=0d0
         if (.not.average_labels.and.(deltar_ordered.or.deltar_isr_restore)) call ordered%reset(na,ny)
         do idx=1,nfold
! F needs the survival factors of the lists: treat their sites first.
            f=idx
            if (deltar_sudakov_remnant) f=mod(idx+naux-1,nfold)+1
            unavailable=.false.
            do a=1,na
               s=sec(a)
               j=row(a)
               r(a)=rw(j,s,f)
               m(a)=mc(j,s,f)
               res(a)=q(s,f)
               fac(a)=ratio(s,f)
               if (r(a).le.0d0.or.res(a).le.q0.or.born(ib).le.0d0) cycle
               i=leader(s,f)
! deltar_fsr_ptmin: gluon emission of a massive quark below the cutoff of
! the shower is unresolved and stays in the S weight.
               if (deltar_fsr_ptmin.gt.0d0.and.fks_j_d(s).gt.nincoming) then
                  emitter=fks_j_d(s)
                  radiated=fks_i_d(s)
                  if (abs(particle_type_d(s,emitter)).eq.3.and.particle_type_d(s,radiated).eq.8.and.
     $                law(min(emitter,radiated))%mass_angle.gt.0d0) then
                     if (shower_ptorig(momenta(:,:,i),radiated,emitter).lt.deltar_fsr_ptmin) then
                        res(a)=0d0
                        cycle
                     endif
                  endif
               endif
! deltar_hf_guard: where the shower forces the branching of a heavy
! flavour of the beam, it has no ordinary first emission. The real
! emission then stays in F.
               if (is.eq.0) error stop 'deltar_mode=3: positive Born without a line'
               if (deltar_hf_guard) then
                  unavailable(a)=no_history
                  if (fks_j_d(s).le.nincoming) then
                     unavailable(a)=no_history.or.res(a).lt.backward_threshold(parton_pdg(fks_j_d(s),j,i))
                  endif
                  if (unavailable(a)) cycle
               endif
               if (deltar_running.and.deltar_born_scales) then
                  if (QCDpower(i).ne.QCDpower(is)+2) error stop 'deltar_born_scales: inconsistent powers of the coupling'
                  fac(a)=fac(a)*(g_strong(is)/g_strong(i))**QCDpower(is)
                  if (deltar_pdf.and.deltar_shower_pdf.lt.2) fac(a)=fac(a)*spectator_factor(fks_j_d(s),i,j,is)
               endif
               if (deltar_shower_pdf.ne.0) then
! Without parton densities there is no first emission: all stays in F.
                  pdf_factor=shower_ratio(fks_j_d(s),res(a),i,j,is,jb,defined)
                  unavailable(a)=.not.defined
                  if (defined) fac(a)=fac(a)*pdf_factor
               else if (deltar_running.and.deltar_pdf.and.fks_j_d(s).le.nincoming) then
                  fac(a)=fac(a)*evolution(fks_j_d(s),res(a),i,j,is,jb)
               endif
            enddo
            flat=0d0
            if (deposit.gt.0d0) flat=born(ib)*volume(f)/deposit
            k=0d0
            y=0d0
            fin=0d0
            do leg=1,nexternal-1
               if (f.gt.naux.and.local_emitter(f).ne.leg) cycle
               lo=edge(leg-1)+1
               hi=edge(leg)
               if (hi.lt.lo) cycle
               pt0=merge(deltar_pt0,0d0,leg.le.nincoming)
               call split_real(flat,r(lo:hi),m(lo:hi),res(lo:hi),q0,
     $              hard,deltar_ratio,fac(lo:hi),law(leg)%density(sites(:,f)),
     $              k(lo:hi),y(lo:hi),fin(lo:hi),deltar_kernel,deltar_run_hard,
     $              deltar_screen,pt0,deltar_project.or.deltar_isr_restore,
     $              unavailable(lo:hi),projected(lo:hi))
               if (share) fsite(ib,leg,f)=sum(fin(lo:hi))
               if (hard_active) then
                  gval=law(leg)%density(sites(:,f))
                  do a=lo,hi
                     call collect(a)
                  enddo
               endif
            enddo
            if (f.le.naux) then
! F comes from the folds X, times the mean of Delta(q) from the two
! lists, Eq. (7.25). What F gets is subtracted from the S weight: of
! each list with the factor of the other list, or with deltar_ordered
! only from the outcomes at or below its scale.
               if (deltar_sudakov_remnant) then
                  do a=1,na
                     if (fin(a).eq.0d0.and.(.not.deltar_isr_restore.or.projected(a).eq.0d0)) cycle
                     if (average_labels) then
                        nx=nx+1
                        xa(nx)=a
                        xf(nx)=f
                        xcut(nx)=res(a)
                        xraw(nx)=fin(a)
                        xres(nx)=0d0
                        fin(a)=0d0
! Only the restored ISR term is still needed for this row.
                        if (.not.(deltar_isr_restore.and.projected(a).ne.0d0)) cycle
                     else
                        v1=survival_above(res(a),t(:,:ends(1)),hazard(:,:ends(1)),deltar_screen)
                        v2=survival_above(res(a),t(:,ends(1)+1:),hazard(:,ends(1)+1:),deltar_screen)
                        fx1=fin(a)*v1
                        fx2=fin(a)*v2
                        if (deltar_ordered) then
                           call ordered%add(t,res(a),fin(a),0.5d0*(fx1+fx2))
                        else
                           half_diff=half_diff+0.5d0*(fx1-fx2)
                        endif
                        fin(a)=0.5d0*(fx1+fx2)
                     endif
                     if (deltar_isr_restore.and.projected(a).ne.0d0) then
! Profile psi of Eq. (7.33), with the coupling at its upper end pT0.
                        if (deltar_isr_shape.ne.0.and.res(a).lt.deltar_pt0) then
                           if (is.le.0) error stop 'deltar_isr_restore: no Born line'
                           if (.not.deltar_running) then
                              i=leader(sec(a),f)
                              alpha=g_strong(i)**2/(4d0*pi)
                           else if (btest(deltar_evolution,0)) then
                              alpha=shower_alpha(.true.,deltar_pt0)
                           else
                              alpha=alphas(max(2d0,hypot(deltar_pt0,deltar_pt0)))
                           endif
                           projected(a)=projected(a)*restoration_profile(res(a),q0,deltar_pt0,alpha,
     $                          parton_pdg_uborn(1:2,jb,is),2d0*sqrt(momenta(0,1,is)*momenta(0,2,is)),deltar_isr_shape)
                        endif
                        if (average_labels) then
                           xres(nx)=projected(a)
                        else
                           call ordered%restore(t,ends(1),res(a),projected(a),v1,v2,credit,half_diff)
                           fin(a)=fin(a)+credit
                        endif
                     endif
                  enddo
               endif
! With deltar_label_average fin is zero here, see label_average below.
               base=base-sum(fin)
               do a=1,na
                  if (fin(a).eq.0d0) cycle
                  i=leader(sec(a),f)
                  if (i.eq.0) error stop 'deltar_mode=3: no line for a real event'
                  unwgt(row(a),i)=fin(a)
               enddo
            else
               p=f-naux
               hazard(:,p)=k
               strength(:,p)=y
               t(:,p)=res
            endif
         enddo
! If the Born fails the cuts there are only real lines, all of them in F.
! Remove the rounding error of the difference.
         if (.not.average_labels.and.is.eq.0.and.all(itype(1:icontr).eq.1.or.
     $        (MCExplicitKLSum.and.native_ids(3,1:icontr).gt.0))) then
            if (abs(base).gt.1d-9*max(norm,tiny(1d0))) error stop 'deltar_mode=3: S weight without a Born'
            base=0d0
         endif
! deltar_shared (rho): take the fraction a = g/(g+rho) of the integral of
! u = R - C - F in the S weight not from the folds X but from the sites
! of the list that does not make the emission, with
! E[sum_p a u/g] = int a u. The expectation does not change, and the
! terms a/g <= 1/rho are bounded.
         if (share.and.is.ne.0.and.born(ib).gt.0d0) then
            shift=0d0
            shared=0d0
            do f=1,nfold
               do lg=1,nexternal-1
                  if (f.gt.naux.and.local_emitter(f).ne.lg) cycle
                  if (law(lg)%coefficient.le.0d0) cycle
                  gl=law(lg)%density(sites(:,f))
                  if (.not.(gl.gt.0d0)) cycle
                  balance=gl/(gl+deltar_shared)
                  u=rmc(ib,lg,f)-fsite(ib,lg,f)
                  if (f.le.naux) then
                     shift=shift-balance*u
                  else
                     lst=merge(1,2,f-naux.le.ends(1))
                     shared(lst)=shared(lst)+deposit*balance*u/gl
                     if (average_labels) sig(f-naux)=sig(f-naux)+deposit*balance*u/gl
                  endif
               enddo
            enddo
            if (.not.(ieee_is_finite(shift).and.all(ieee_is_finite(shared))))
     $         error stop 'deltar_shared: invalid weight'
! List 1 gets shift + shared(2) and list 2 shift + shared(1).
! label_average adds sum(sig)/2 itself.
            if (average_labels) then
               base=base+shift
            else
               base=base+shift+0.5d0*(shared(1)+shared(2))
               half_diff=half_diff+0.5d0*(shared(2)-shared(1))
            endif
            moved=moved+shift+0.5d0*(shared(1)+shared(2))
         endif
         if (hard_active) call finish_units()
         if (average_labels) then
            call label_average(born(ib),base,t,hazard,strength,sig,xcut(:nx),xraw(:nx),xres(:nx),
     $           radiative,w0,xfin(:nx))
            if (is.eq.0.and.all(itype(1:icontr).eq.1.or.
     $           (MCExplicitKLSum.and.native_ids(3,1:icontr).gt.0))) then
               if (abs(w0).gt.1d-9*max(norm,tiny(1d0))) error stop 'deltar_mode=3: S weight without a Born'
               w0=0d0
            endif
            do idx=1,nx
               if (xfin(idx).eq.0d0) cycle
               i=leader(sec(xa(idx)),xf(idx))
               if (i.eq.0) error stop 'deltar_mode=3: no line for a real event'
               unwgt(row(xa(idx)),i)=xfin(idx)
            enddo
         else
            call combine_first(born(ib),base,ends,t,hazard,strength,radiative,w0,
     $                         half_diff,deltar_screen,ordered)
         endif
         if (w0.ne.0d0) then
            if (is.eq.0) error stop 'deltar_mode=3: S weight without a Born line'
            unwgt(ib,is)=w0
         endif
         do p=1,ny
            do a=1,na
               if (radiative(a,p).eq.0d0) cycle
               i=leader(sec(a),p+naux)
               if (i.eq.0) error stop 'deltar_mode=3: no line for a first emission'
               unwgt(row(a),i)=radiative(a,p)
            enddo
         enddo
         deallocate(unavailable,projected)
         if (average_labels) deallocate(xa,xf,xcut,xraw,xres,xfin,sig)
         deallocate(sec,row,r,m,res,fac,k,y,fin,radiative,hazard,strength,t)
      enddo
      do i=1,icontr
         wgts(1,i)=sum(unwgt(1:niproc(i),i))
      enddo
! Check for every draw that S0 + W + F is the NLO weight, Eq. (7.38).
! deltar_shared changes it by moved, the difference of two estimates of
! the same integral.
      signed_w=sum(wgts(1,1:icontr))
      norm=max(norm,abs(moved),sum(abs(wgts(1,1:icontr))),tiny(1d0))
      if (.not.ieee_is_finite(signed_w).or.abs(signed_w-reference-moved).gt.1d-9*norm)
     $    error stop 'deltar_mode=3: S0 + W + F differs from the NLO weight'
      if (hard_active) call transport()
! The jet cut on the event records acts on the final weights only.
      if (deltar_outer_ptj.gt.0d0) call outer_partition(is,etoi)
      contains

      subroutine collect(a)
! MCExplicitKLSum: the hard term of one real row before the survival
! factors.
      use deltar_hard, only: start_share
      use mint_module, only: hard_counts
      integer,intent(in) :: a
      double precision rho,pt
      logical passed
      if (r(a).eq.0d0) return
      passed=born(ib).gt.0d0
      if (passed.and.res(a).le.q0) return
      if (cell_of(sec(a),f).eq.0.and.f.gt.naux) return
      nunit=nunit+1
      associate(x=>units(nunit))
      x%cell=cell_of(sec(a),f)
      x%flavour=row(a)
      x%carrier=leader(sec(a),f)
      x%site=f
      x%mark=max(0,f-naux)
      x%r=r(a)
      x%m=m(a)
      x%q=res(a)
      x%q0=q0
      x%born=passed
      x%open=.not.unavailable(a)
      x%twice=projected(a)
      x%once=fin(a)+flat*gval*(y(a)-k(a))
      x%psi=1d0
      x%e1=1d0
      x%e2=1d0
      rho=1d0
      pt=merge(deltar_pt0,0d0,leg.le.nincoming)
      if (pt.gt.0d0) rho=(res(a)/hypot(res(a),pt))**2
      x%phi=start_share(r(a),m(a),passed,res(a),q0,rho,x%open)
! No site can be here: the hard term has no part in W either.
      if (x%phi.gt.0d0.and..not.gval.gt.0d0) then
         x%phi=0d0
         hard_counts(3)=hard_counts(3)+1
      endif
      x%cf=1d0
      if (f.gt.naux) x%cf=0.5d0*deposit/(volume(f)*gval)
      if (passed.and.projected(a).ne.0d0) x%psi=local_profile(res(a),q0,
     $     parton_pdg_uborn(1:2,jb,is),2d0*sqrt(momenta(0,1,is)*momenta(0,2,is)))
      if (f.gt.naux.and.x%phi.eq.0d0) nunit=nunit-1
      end associate
      end subroutine

      subroutine finish_units()
      use deltar_hard, only: hard_survival
      if (nunit.gt.unit0) call hard_survival(units(unit0+1:nunit),t,hazard,ends,average_labels)
      unit0=nunit
      end subroutine

      subroutine transport()
! MCExplicitKLSum: add the shared hard term to the rows of each sector and
! one more row per real point for the part of the other sectors.
      use deltar_hard, only: hard_transport,ncell,exported,real_weight
      integer n,c,row0,row1
      double precision w(3),check,total,checked,scale
      integer,allocatable :: carrier(:)
      total=0d0
      checked=0d0
      scale=0d0
      if (allocated(exported)) deallocate(exported,real_weight)
      allocate(exported(nrow,ncell),real_weight(nrow,ncell),carrier(ncell))
      exported=0d0
      real_weight=0d0
      carrier=0
      do n=1,nunit
         associate(x=>units(n))
         c=x%cell
         if (c.eq.0) error stop 'MCExplicitKLSum: real point without histories'
         call hard_transport(x,w,check)
         if (x%carrier.eq.0) error stop 'MCExplicitKLSum: no line for a real event'
         unwgt(x%flavour,x%carrier)=unwgt(x%flavour,x%carrier)+(w(1)+w(2))
         exported(x%flavour,c)=exported(x%flavour,c)+w(3)
         real_weight(x%flavour,c)=x%r
         carrier(c)=x%carrier
         total=total+sum(w)
         checked=checked+check
! The term of the sector itself cancels in check. Allow for its rounding
! error if the other histories have almost no share.
         scale=scale+sum(abs(w))+1d-4*abs(x%cf)*(abs(x%r)+abs(x%m))
         end associate
      enddo
      if (.not.ieee_is_finite(total).or.abs(total-checked).gt.1d-9*max(scale,tiny(1d0)))
     $    error stop 'MCExplicitKLSum: inconsistent shares of the hard term'
      row0=icontr
      do c=1,ncell
         if (carrier(c).eq.0) cycle
         if (all(exported(:,c).eq.0d0)) cycle
         call append_event_row(carrier(c))
         unwgt(1:niproc(icontr),icontr)=exported(1:niproc(icontr),c)
      enddo
      row1=icontr
      if (row1.gt.row0) then
         call extend(row1)
         i=row0
         do c=1,ncell
            if (carrier(c).eq.0) cycle
            if (all(exported(:,c).eq.0d0)) cycle
            i=i+1
            first_term(i)=1
            first_cell(i)=c
            first_kind(i)=first_kind(carrier(c))
            first_scale(i)=first_scale(carrier(c))
         enddo
      endif
      do i=1,icontr
         wgts(1,i)=sum(unwgt(1:niproc(i),i))
      enddo
      norm=max(norm,scale,sum(abs(wgts(1,1:icontr))))
      if (abs(sum(wgts(1,1:icontr))-reference-moved-total).gt.1d-9*norm)
     $    error stop 'MCExplicitKLSum: S0 + W + F differs from the NLO weight'
      end subroutine

      subroutine extend(n)
      integer,intent(in) :: n
      double precision,allocatable :: s(:)
      integer,allocatable :: a1(:),a2(:),a3(:)
      integer m0
      m0=size(first_scale)
      allocate(s(n),a1(n),a2(n),a3(n))
      s=0d0
      a1=0
      a2=0
      a3=0
      s(:m0)=first_scale
      a1(:m0)=first_kind
      a2(:m0)=first_term
      a3(:m0)=first_cell
      call move_alloc(s,first_scale)
      call move_alloc(a1,first_kind)
      call move_alloc(a2,first_term)
      call move_alloc(a3,first_cell)
      end subroutine

      end subroutine

! Jet cut on the event records (deltar_outer_ptj, deltar_outer_sample).
! outer_class marks each row: 1 the real record passes, 2 it fails, 3 no
! emission (for merged samples 3 passes and 4 fails).
      subroutine outer_partition(empty_carrier,etoi)
      use weight_lines, only: icontr,niproc,unwgt,wgts,parton_pdg,momenta,y_bst,itype,
     $     ifold_cnt,outer_class,parton_pdg_uborn,nFKS
      implicit none
      include 'nexternal.inc'
      include 'run.inc'
      include 'cuts.inc'
      integer,intent(in) :: empty_carrier,etoi(:,:)
      integer i,j,jb,cl
      logical prev(nexternal),passed,keep
      if (allocated(outer_class)) deallocate(outer_class)
      allocate(outer_class(maxval(niproc(1:icontr)),icontr))
      outer_class=0
      do i=1,icontr
         prev=.false.
         do j=1,niproc(i)
            if (unwgt(j,i).eq.0d0) cycle
            if (i.eq.empty_carrier) then
               cl=3
! The rows of the S0 line are in the order of the Born flavours.
               if (fxfx_delta) then
                  if (fx_projected.eq.0) error stop 'fxfx_delta: missing cut of the Born'
                  passed=fx_projected.eq.1
               else if (deltar_outer_sample.ge.4) then
                  if (hard.le.0d0.or..not.allocated(outer_born)) error stop 'deltar_outer_sample: missing Born momenta'
                  jb=etoi(j,nFKS(i))
                  call measure(outer_born,parton_pdg_uborn(1:nexternal-1,jb,i),0)
               endif
            else
               if (itype(i).ne.1) error stop 'deltar_outer_ptj: unexpected type of line'
               if (fxfx_delta) then
                  if (.not.allocated(fx_real)) error stop 'fxfx_delta: missing cut of the real record'
                  if (fx_real(nFKS(i),ifold_cnt(i)).eq.0) error stop 'fxfx_delta: missing cut of the real record'
                  passed=fx_real(nFKS(i),ifold_cnt(i)).eq.1
               else
                  call measure(momenta(:,:,i),parton_pdg(:,j,i),1)
               endif
               cl=merge(1,2,passed)
            endif
            outer_class(j,i)=cl
            if (fxfx_delta.and.cl.eq.3) outer_class(j,i)=merge(3,4,passed)
! Samples 1 to 3 select one class, 4 and 5 all records that pass or fail.
            keep=deltar_outer_sample.eq.0.or.cl.eq.deltar_outer_sample
            if (deltar_outer_sample.ge.4) keep=passed.eqv.(deltar_outer_sample.eq.4)
            if (.not.keep) unwgt(j,i)=0d0
         enddo
         if (deltar_outer_sample.ne.0) wgts(1,i)=sum(unwgt(1:niproc(i),i))
      enddo
      contains
      subroutine measure(p,ids,extra)
! The jets of passcuts with the threshold deltar_outer_ptj. All light
! partons must be in different jets, except one (extra) in a real record.
! Keep the result for rows with the same jet inputs.
      double precision,intent(in) :: p(0:,:)
      integer,intent(in) :: ids(:),extra
      integer k,njet,nqcd,jet(nexternal)
      logical isjet(nexternal)
      double precision pqcd(0:3,nexternal),pjet(0:3,nexternal),cy,sy
      double precision,parameter :: axis(3)=[0d0,0d0,1d0]
      isjet=.false.
      isjet(1:size(ids))=abs(ids).le.maxjetflavor.or.abs(ids).eq.21
      isjet(:nincoming)=.false.
      if (count(isjet).le.extra) error stop 'deltar_outer_ptj needs a Born with at least one light jet'
      if (all(isjet.eqv.prev)) return
      cy=cosh(y_bst(i))
      sy=sinh(y_bst(i))
      nqcd=0
      do k=nincoming+1,size(ids)
         if (.not.isjet(k)) cycle
         nqcd=nqcd+1
         call boostwdir2(cy,sy,cy-1d0,axis,p(:,k),pqcd(0,nqcd))
      enddo
      call amcatnlo_fastjetppgenkt_etamax_timed(pqcd,nqcd,jetradius,deltar_outer_ptj,
     $     etaj,jetalgo,pjet,njet,jet)
      passed=njet.ge.nqcd-extra
      prev=isjet
      end subroutine measure
      end subroutine outer_partition
      end module
