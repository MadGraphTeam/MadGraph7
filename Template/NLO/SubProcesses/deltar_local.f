! Adapter for the scalar nominal QCD path of the local
! first-emission prescription. X is the original folded radiation
! integral. Append two independent Poisson lists at the *same Born*.
! Only the radiation coordinates change. MINT's draw and grid stay put.
      module deltar_local
      use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
      use mint_module, only: max_fold,max_mint_folds,ndim,ifold,imode,first_norms
      use deltar_first, only: proposal,split_real,combine_first,resolution,survival_above,
     $     ordered_debit,shower_ptorig,continuation_pt,restoration_profile
      use deltar_label, only: label_average
      use deltar_hard, only: hard_active
      implicit none
      private
      public local_setup,local_reset,local_site,local_born,local_draw,local_combine,
     $       enabled,naux,nfold,sites,local_emitter,site_limit,local_history,local_open,local_report
      logical :: enabled=.false.
      integer :: naux=0,nfold=0,ends(0:2),site_limit=max_mint_folds
      double precision :: volume(max_fold),sites(3,max_fold)
      double precision :: deposit,hard
      double precision,allocatable :: outer_born(:,:)
      integer :: local_emitter(max_fold)
      public save_fx_outer
      integer :: fx_projected=0
      integer,allocatable :: fx_real(:,:)
      type(proposal),allocatable :: law(:)
! deltar_shower_pdf: numbers and real weights of the resolved histories.
! 1 shower densities used. 2 no shower density of the mother, 3 a density
! of the hard set is not positive: both have no hazard and stay in F.
! 4 is the part of 1 with the daughter at the floor of PYTHIA. The last
! weight is the hazard removed by the cap.
      integer(8) :: pdf_number(4)=0
      double precision :: pdf_weight(5)=0d0
! The shower supplies perturbative inputs only. No random numbers or
! kinematic histories cross this interface. All scales are in GeV.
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
     $    error stop 'DeltaR: shower evolution needs running and shower ordering'
      if (btest(deltar_evolution,1).and..not.deltar_pdf)
     $    error stop 'DeltaR: shower PDF evolution needs deltar_pdf'
      if (any(lpp.ne.1)) error stop 'DeltaR: shower inputs require proton beams'
      mcmass=0d0
      include 'MCmasses_PYTHIA8.inc'
      rc=mg7_deltar_init_inputs_v1(ebeam,mcmass(4:5),scales)
      if (rc.lt.0) error stop
     $    'deltar_evolution: set pythia8_path or DELTAR_PYTHIA8 to the PYTHIA of nlo_delta_options.rst, compile again'
      if (rc.ne.0.or..not.all(ieee_is_finite(scales)))
     $    error stop 'deltar_evolution: PYTHIA gives no shower inputs, see its messages above'
      if (deltar_qcut.lt.max(scales(2),scales(3))) error stop 'deltar_qcut is below the cutoff of the shower'
      if (btest(deltar_evolution,0).and.abs(scales(1)-deltar_pt0).gt.1d-10)
     $    error stop 'DeltaR: set deltar_pt0 to the initialized ISR scale for the shower coupling'
      if (abs(scales(4)-shower_floor([4,0])).gt.1d-10.or.abs(scales(5)-shower_floor([5,0])).gt.1d-10)
     $    error stop 'DeltaR: inconsistent heavy-flavour thresholds'
      write(*,*) 'MG7_DR3 evolution, pt0, ISR/FSR floors and heavy thresholds:',deltar_evolution,scales
      if (deltar_shower_pdf.ne.0) call print_shower_pdf()
      end subroutine

! The provider accepts PYTHIA set 13 only and stops on any other. The
! table allows a comparison with an independent copy of both sets.
      subroutine print_shower_pdf()
      implicit none
      include 'run.inc'
      integer k,n
      integer,parameter :: id(4)=[2,-1,21,4]
      double precision,parameter :: x(3)=[1d-3,1d-2,2d-1],q(3)=[1.5d0,5d0,40d0]
      double precision,external :: pdg2pdf
      write(*,*) 'MG7_DR3 shower_pdf, PYTHIA set of both beams:',deltar_shower_pdf,' 13'
      do k=1,4
         do n=1,3
            write(*,'(a,i4,2f8.4,2es24.15)') ' MG7_DR3 shower_pdf id x q, x*f of the shower and of the hard set:',
     $           id(k),x(n),q(n),x(n)*shower_pdf(1,merge(0,id(k),id(k).eq.21),x(n),q(n)),
     $           x(n)*pdg2pdf(lpp(1),merge(0,id(k),id(k).eq.21),1,x(n),max(2d0,q(n)))
         enddo
      enddo
      end subroutine

! End of the job. The shares are fractions of the real weight of these
! histories, as sampled in this job (an integral in step 1).
      subroutine local_report()
      implicit none
      include 'run.inc'
      double precision norm
      if (deltar_shower_pdf.eq.0.or.imode.lt.1) return
      norm=max(sum(pdf_weight(1:3)),tiny(1d0))
      write(*,*) 'MG7_DR3 shower_pdf histories: used, no shower density, no hard density, daughter at floor:',pdf_number
      write(*,*) 'MG7_DR3 shower_pdf shares of R of the last three, and capped hazard over R:',pdf_weight(2:5)/norm
      end subroutine

      double precision function shower_alpha(is_isr,q)
      implicit none
      logical,intent(in) :: is_isr
      double precision,intent(in) :: q
      integer rc
      rc=mg7_deltar_alpha_v1(merge(1,0,is_isr),q,shower_alpha)
      if (rc.ne.0) error stop 'DeltaR: invalid shower coupling'
      end function

      double precision function shower_pdf(beam,id,x,q)
      implicit none
      integer,intent(in) :: beam,id
      double precision,intent(in) :: x,q
      integer rc
      rc=mg7_deltar_pdf_v1(beam,merge(21,id,id.eq.0),x,q,shower_pdf)
      if (rc.ne.0) error stop 'DeltaR: invalid shower PDF'
      end function

! Keep the original total limit for Cartesian folding and the 32-site
! lattice. A larger lattice gets 512 additional slots for both lists
! together. Exceeding the space still stops the draw in proposal%draw.
      subroutine reserve_sites(nx,lattice,limit)
      integer,intent(in) :: nx
      logical,intent(in) :: lattice
      integer,intent(out) :: limit
      if (nx.lt.1.or.nx.ge.max_mint_folds) error stop 'DeltaR mode 3 needs space for radiation proposals'
      limit=max_mint_folds
      if (lattice.and.nx.gt.32) limit=limit+nx
      if (limit.gt.max_fold) error stop 'DeltaR mode 3: lattice exceeds site storage'
      end subroutine reserve_sites

      subroutine local_setup(capacity,split)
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
      if (.not.ieee_is_finite(deltar_outer_ptj).or.deltar_outer_ptj.lt.0d0.or.
     $    deltar_outer_sample.lt.0.or.deltar_outer_sample.gt.5.or.
     $    (deltar_outer_ptj.eq.0d0.and.deltar_outer_sample.ne.0))
     $    error stop 'DeltaR: invalid outer jet partition'
      outer_active=deltar_outer_ptj.gt.0d0
      outer_marker=0
      if (outer_active) then
         if (.not.((ickkw.eq.0.and..not.fxfx_delta).or.(ickkw.eq.3.and.fxfx_delta)).or.
     $       .not.(ptj.gt.0d0.and.deltar_outer_ptj.ge.ptj)
     $       .or.(any(deltar_outer_sample.eq.[2,5]).and.deltar_outer_ptj.eq.ptj))
     $       error stop 'DeltaR: need an unmerged jet sample and an outer cut above the internal ptj'
         if (fxfx_delta.and.(.not.any(deltar_outer_sample.eq.[0,4,5])))
     $       error stop 'FxFx Delta: outer cut requires sample 0, 4 or 5'
         write(*,*) 'MG7_DR3 outer ptj and sample (1/2 real pass/fail, 3 empty, 4/5 all pass/fail):',
     $        deltar_outer_ptj,deltar_outer_sample
! An inclusive annotation leaves both the integration and unweighting
! law unchanged. A separate integral must use its own envelope.
         if (deltar_outer_sample.ne.0) outer_marker=[merge(2,1,deltar_outer_sample.ge.4),deltar_outer_sample,
     $       maxjetflavor,
     $       transfer([ptj,deltar_outer_ptj,jetalgo,jetradius,etaj],[0_int32])]
         if (fxfx_delta.and.deltar_outer_sample.ne.0) outer_marker(1)=3
      endif
      if (.not.MCVirtualInS.or..not.FKSExplicitSum.or.
     $    .not.MCSubtractionAtFixedFlow.or.MCSFoldCopies.ne.1)
     $    error stop 'DeltaR mode 3 requires MCVirtualInS, FKSExplicitSum, fixed flow, MCSFoldCopies=1'
      if (capacity.ne.1.or.split.ne.0.or.born_spreading.or.separate_flavour_configs)
     $    error stop 'DeltaR mode 3 requires scalar, combined ISR/FSR and flavours, no Born spreading'
      if (.not.all(ieee_is_finite([deltar_qcut,deltar_ratio,deltar_density])).or.
     $    deltar_qcut.le.0d0.or.deltar_ratio.lt.1d0.or.deltar_density.lt.1d0)
     $    error stop 'DeltaR mode 3: invalid qcut, ratio or density'
      if (deltar_strength.ne.1d0.or.deltar_cap.ne.0d0.or.deltar_trials.ne.1.or.
     $    .not.deltar_damping.or..not.deltar_guard.or.deltar_profile.ne.0.or.deltar_qfactor.ne.1d0)
     $    error stop 'DeltaR mode 3 requires forward-trial parameters at their defaults'
      if (deltar_kernel.lt.0.or.deltar_kernel.gt.2)
     $    error stop 'DeltaR mode 3: invalid first-emission kernel'
      if (deltar_screen.lt.0.or.deltar_screen.gt.2.or.deltar_ordering.lt.0.or.deltar_ordering.gt.2.or.
     $    .not.ieee_is_finite(deltar_pt0).or.deltar_pt0.lt.0d0)
     $    error stop 'DeltaR mode 3: invalid screen, ordering or pt0'
      if (.not.ieee_is_finite(deltar_shared).or.deltar_shared.lt.0d0)
     $    error stop 'DeltaR mode 3: invalid sharing density'
      if (deltar_ordered.and..not.deltar_sudakov_remnant)
     $    error stop 'DeltaR mode 3: ordered debit requires survival on the complement'
      if (.not.ieee_is_finite(deltar_fsr_ptmin).or.deltar_fsr_ptmin.lt.0d0.or.
     $    (deltar_fsr_ptmin.gt.0d0.and.deltar_ordering.eq.0))
     $    error stop 'DeltaR mode 3: invalid FSR threshold or ordering'
      if (deltar_isr_restore.and.(deltar_pt0.le.0d0.or.deltar_project.or..not.deltar_sudakov_remnant))
     $    error stop 'DeltaR mode 3: ISR restoration needs positive pt0, no projection and remnant survival'
      if (deltar_isr_shape.lt.0.or.deltar_isr_shape.gt.2.or.
     $    (deltar_isr_shape.ne.0.and..not.deltar_isr_restore))
     $    error stop 'DeltaR mode 3: invalid ISR restoration profile'
! Label averaging replaces every weight by its exact expectation over the
! site labels of the two lists given their union (deltar_label.f90).
      if (deltar_label_average.and.(deltar_screen.ne.1.or.deltar_ordered.or..not.deltar_sudakov_remnant))
     $    error stop 'DeltaR mode 3: label averaging needs screen 1, no ordered debit and remnant survival'
      if (deltar_isr_control.lt.0.or.deltar_isr_control.gt.3)
     $    error stop 'DeltaR mode 3: invalid ISR quadrature control'
      if (deltar_isr_control.ne.0.and.(deltar_kernel.ne.2.or.deltar_shared.ne.0d0.or.
     $    .not.deltar_isr_cover.or.deltar_isr_shape.ne.2.or.any(lpp.ne.1)))
     $    error stop 'DeltaR mode 3: ISR controls need pp, kernel 2, full ISR coverage, shape 2 and no sharing'
      if (deltar_shower_start.lt.0.or.deltar_shower_start.gt.1)
     $    error stop 'DeltaR mode 3: deltar_shower_start is 0 or 1'
      if (hard_law.ne.0) then
! One hard sum with native first emissions. Every setting outside the
! tested construction is refused, also at step 0.
         if (ickkw.ne.0.or.fxfx_delta) error stop 'MCExplicitKLSum in mode 3 is unmerged only'
         if (deltar_kernel.ne.2.or.deltar_screen.ne.1.or.deltar_ordering.ne.2.or..not.deltar_sudakov_remnant.or.
     $       .not.deltar_running)
     $       error stop 'hard_law=1 needs kernel 2, screen 1, ordering 2, running and remnant survival'
         if (deltar_project.or.deltar_ordered.or.deltar_shared.ne.0d0.or.deltar_fsr_ptmin.ne.0d0.or.
     $       deltar_dipoles.or.deltar_born_scales.or.deltar_run_hard)
     $       error stop 'hard_law=1: projection, ordered debit, sharing, FSR threshold, dipoles, Born scales or run_hard'
      endif
      if (deltar_shower_pdf.lt.0.or.deltar_shower_pdf.gt.2) error stop 'DeltaR: deltar_shower_pdf is 0, 1 or 2'
      if (deltar_shower_pdf.ne.0) then
         if (.not.deltar_running.or..not.deltar_pdf.or..not.btest(deltar_evolution,1).or.deltar_run_hard)
     $       error stop 'deltar_shower_pdf needs running, pdf and shower evolution 2 or 3, without run_hard'
         if (ickkw.ne.0.or.fxfx_delta.or.MCExplicitKLSum)
     $       error stop 'deltar_shower_pdf is unmerged only, without the history sum'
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
      write(*,*) 'MG7_DR3 qcut ratio density running:',
     $           deltar_qcut,deltar_ratio,deltar_density,deltar_running
      write(*,*) 'MG7_DR3 kernel sudakov_remnant run_hard:',
     $           deltar_kernel,deltar_sudakov_remnant,deltar_run_hard
      write(*,*) 'MG7_DR3 screen pt0 project dipoles pdf ordering:',
     $           deltar_screen,deltar_pt0,deltar_project,deltar_dipoles,deltar_pdf,deltar_ordering
      write(*,*) 'MG7_DR3 shared ordered fsr_ptmin:',deltar_shared,deltar_ordered,deltar_fsr_ptmin
      write(*,*) 'MG7_DR3 isr_cover:',deltar_isr_cover
      if (deltar_label_average) write(*,*) 'MG7_DR3 label_average:',deltar_label_average
      if (deltar_isr_shape.ne.0) write(*,*) 'MG7_DR3 isr_shape:',deltar_isr_shape
      if (deltar_isr_control.ne.0) write(*,*) 'MG7_DR3 isr_control:',deltar_isr_control
      write(*,*) 'MG7_DR3 shower_start:',deltar_shower_start
      if (hard_law.ne.0) write(*,*) 'MG7_DR3 hard_law survival start:',hard_law,hard_u,hard_phi
      write(*,*) 'MG7_DR3 isr_restore hf_guard born_scales:',deltar_isr_restore,deltar_hf_guard,deltar_born_scales
      end subroutine

! Scalar joint mode only. Capture immediately after a successful
! passcuts, before inverse histories or other sectors overwrite the
! scale and matching caches. The shared Born is common to all sites.
      subroutine save_fx_outer(sector,fold)
      include 'nFKSconfigs.inc'
      integer,intent(in) :: sector,fold
      integer fx_outer_result
      common /dr3_fx_outer/ fx_outer_result
      if (fx_outer_result.lt.1.or.fx_outer_result.gt.3) error stop 'FxFx Delta: missing cut result'
      if (sector.eq.0) then
         if (fx_projected.ne.0.and.fx_projected.ne.fx_outer_result) error stop 'FxFx Delta: inconsistent Born outer cut'
         fx_projected=fx_outer_result
      else
         if (sector.lt.1.or.sector.gt.fks_integrated.or.fold.lt.1.or.fold.gt.nfold)
     $      error stop 'FxFx Delta: invalid outer cut owner'
         if (.not.allocated(fx_real)) then
            allocate(fx_real(fks_integrated,max_fold))
            fx_real=0
         endif
         if (fx_real(sector,fold).ne.0.and.fx_real(sector,fold).ne.fx_outer_result)
     $      error stop 'FxFx Delta: inconsistent real outer cut'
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
      if (f.gt.nfold) error stop 'DeltaR: unknown radiation site'
      volume(f)=vol
      if (f.le.naux) sites(:,f)=z
      end subroutine

! In the joint mode the type-2 prefactor already includes D_B. Only the
! auxiliary radiation measure goes into Z_X. Keep D_B on the injected
! Born, in the B_X/Z_X denominator and on the untouched virtual term.
      subroutine fxfx_deposit(isr,raw,db,flat,vol,weighted,z)
      logical,intent(in) :: isr
      double precision,intent(in) :: raw,db,flat,vol
      double precision,intent(inout) :: weighted,z
      double precision dz
      if (.not.all(ieee_is_finite([raw,db,flat,vol,weighted,z])).or.
     $    raw.lt.0d0.or.db.lt.0d0.or.db.gt.1d0.or.flat.le.0d0.or.vol.lt.0d0)
     $   error stop 'FxFx Delta: invalid Born prefactor'
      if (weighted.ne.raw*db) error stop 'FxFx Delta: inconsistent Born reweighting'
      if (raw.eq.0d0.or.db.eq.0d0) return
      if (weighted.le.0d0) error stop 'FxFx Delta: Born prefactor underflow'
      if (isr) then
         dz=vol
         weighted=flat*vol*db
      else
         dz=raw/flat
      endif
      z=z+dz
      if (.not.all(ieee_is_finite([z,dz,weighted])).or.dz.le.0d0.or.weighted.le.0d0)
     $   error stop 'FxFx Delta: degenerate Born deposit'
      end subroutine

! The regulated Born contribution is deposited with an auxiliary
! radiation Jacobian. Recover the common factor Z_X such that the
! type-2 sum per flavour is Z_X b_j. Both multichannel enhancement
! and luminosity multiply b_j later. Do this BEFORE channel enhancement.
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
      if (.not.born%event_projection) error stop 'DeltaR mode 3 requires event projection'
      if (fxfx_delta) then
         if (raw_b.eq.0d0.or.db.eq.0d0) then
            if (f_b.ne.0d0) error stop 'FxFx Delta: nonzero carrier for zero Born'
            return
         endif
      elseif (f_b.le.0d0) then
         return
      endif
      flat=plain_born_measure(born)*born_sym
      if (.not.(flat.gt.0d0)) error stop 'DeltaR: invalid underlying Born density'
! The auxiliary ISR chart for a passing endpoint integrates to the
! regulated volume, not unity. Deposit just the Born uniformly in the
! original cube. The subtracted NLO terms retain the native Jacobians.
! An FSR endpoint can depend on the radiation, so keep its normalized
! native deposit (compute_prefactors_nbody removes its cutoff factor).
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
! Keep the compact Born used by generate_born_event, before any optional
! MC mass reshuffling. Only the first valid deposit reaches this point
! after local_reset. The driver checks the shared Born across folds.
      if (deltar_outer_sample.ge.4) outer_born=born%p
! A single hard reference. A Born jet supplies a lower radiation
! scale than the partonic collision energy. Massive quarks have no
! massless collinear pole but contribute to the proposal intensity.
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
! Independent Poisson processes for the coloured Born legs. All
! flavour changes and FKS partitions of one leg compete at a single
! site. The marks of all legs compete for the same hardest emission.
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
     $   error stop 'DeltaR: no hard scale or coloured radiator'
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

! The next shower owns any non-perturbative forced branching.
! This is the PYTHIA8 SimpleSpaceShower::forcedBranchingPTmax
! implementation for the masses written in the LHE header.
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

! On the backward-evolution leg replace f_R(mu_F,R)/f_B(mu_F,B)
! by f_R(q)/f_B(q). All x factors and fluxes stay in the native R.
! The ratio multiplies the hazard and optionally the hard difference.
! Keep fixed scales where the perturbative PDF ratio is undefined.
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
! Evolve in the shower set on both sides of each ratio. The hard
! anchor and the subtraction keep the original luminosity.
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
      if (.not.ieee_is_finite(evolution)) error stop 'DeltaR: invalid PDF evolution'
      end function

! deltar_shower_pdf. The matched first emission of the shower has the
! density ratio f_S(x_R,q)/f_S(x_B,q) of the emitting leg and nothing
! else, with the shower set S. The native row carries the ratio of the
! hard set H instead: f_H(x_R,mu_R)/f_H(x_B,mu_B) on every incoming leg.
! Return the first ratio over the second. x, flavours and scales come
! from the rows themselves. The MC kernel has those of the real row.
! Mode 1 leaves the native ratio on the legs that do not emit, mode 2
! removes it there too. FSR has no emitting beam. As in PYTHIA, x*f_S of
! the daughter is at least 1d-10 (cause 4 if this acts). There is no
! ratio if the shower has no density of the mother (cause 2) or if a
! density of the hard set is not positive (cause 3).
      double precision function shower_ratio(beam,q,ir,jr,ib,jb,cause)
      use weight_lines, only: bjx,parton_pdg,parton_pdg_uborn,scales2
      implicit none
      include 'nexternal.inc'
      include 'run.inc'
      integer,intent(in) :: beam,ir,jr,ib,jb
      double precision,intent(in) :: q
      integer,intent(out) :: cause
      integer k,fr,fb
      double precision xr,xb,hr,hb,sr,sb
      double precision,external :: pdg2pdf
      shower_ratio=1d0
      cause=1
      do k=1,nincoming
         if (k.ne.beam.and.deltar_shower_pdf.lt.2) cycle
         fr=parton_pdg(k,jr,ir)
         fb=parton_pdg_uborn(k,jb,ib)
         if (fr.eq.21) fr=0
         if (fb.eq.21) fb=0
         if (k.ne.beam.and.fr.ne.fb) error stop 'DeltaR: flavour of the spectator changes'
         xr=bjx(k,ir)
         xb=bjx(k,ib)
         hr=pdg2pdf(lpp(k),fr,k,xr,sqrt(scales2(3,ir)))
         hb=pdg2pdf(lpp(k),fb,k,xb,sqrt(scales2(3,ib)))
         if (min(hr,hb).le.0d0) then
            cause=3
            return
         endif
         shower_ratio=shower_ratio*(hb/hr)
         if (k.ne.beam) cycle
         sr=shower_pdf(k,fr,xr,q)
         sb=shower_pdf(k,fb,xb,q)
         if (sr.le.0d0) then
            cause=2
            return
         endif
         if (xb*sb.lt.1d-10) cause=4
         shower_ratio=shower_ratio*(sr/max(sb,1d-10/xb))
      enddo
      if (.not.(ieee_is_finite(shower_ratio).and.shower_ratio.gt.0d0))
     $    error stop 'DeltaR: invalid shower PDF ratio'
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

! Endpoint profile of the restored ISR term, as in local_combine.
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

! Is the hard sum of this outer cell needed? No label can receive
! anything from an ineligible owner. A list site only carries the part
! that continues from the first emission.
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

! Record one labelled history in its active native context, before its
! counterterm is evaluated. The Born flow has just been drawn. The
! record holds all that another owner needs: the native resolution and
! limits, the reference survival and the final colours and start.
      subroutine local_history(ihist,sector,i_outer,j_outer,own,p,p_projected,born,endpoint,weight,flow,needed)
      use deltar_hard, only: hard_row,hard_append,reference_survival,hard_u,hard_phi,hard_uncut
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
! born: the physical Born passes the cuts. endpoint: it has a soft limit.
! weight: Born matrix element of this history, just evaluated.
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
      if (.not.split_type_d(sector,qcd_pos)) error stop 'Hard sum: QCD splittings only'
      y%ihist=ihist
      y%flow=abs(flow)
      y%i=i_outer
      y%j=j_outer
      y%isr=j.le.nincoming
      y%born=born
      y%endpoint=endpoint
      x_born=xbjrk_cnt(:,0)
      if (.not.endpoint) then
! Final-state recoil: the beams of the Born are those of the real. The
! initial-state Born of two massless partons can be too light for the
! momentum check of its soft limit. Such a Born must fail the cuts.
! It has no counterterm and nothing below depends on its beams.
         if (y%isr.or.initial_recoil_leg.gt.0) then
            if (born) error stop 'Hard sum: initial-state history without endpoint'
            hard_uncut=hard_uncut+1
         endif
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
! Colour charges of the underlying Born, for the reference only.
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
      double precision fx1,fx2,half_diff,pt0,shortfall,neg_survival
      double precision v1,v2,credit,pdf_factor
      integer cause
      logical no_history
      logical,allocatable :: unavailable(:)
      double precision,allocatable :: projected(:)
      integer,allocatable :: leader(:,:),sec(:),row(:)
      double precision,allocatable :: rw(:,:,:),mc(:,:,:),q(:,:),ratio(:,:),born(:),nlo(:)
      double precision,allocatable :: radiative(:,:),hazard(:,:),strength(:,:),t(:,:),h(:,:)
      double precision,allocatable :: r(:),m(:),res(:),fac(:),k(:),y(:),fin(:)
      double precision reference,norm,signed_w,base,w0,empty(2),debit(2),flat,alpha,pi,local_q,q0
      double precision,external :: alphas
! Shared folding (deltar_shared > 0): rmc = R - C and fsite = F of each
! fold or site, per projected flavour and radiating Born leg.
      logical share
      integer lg,lst
      double precision shared(2),shift,moved,gl,balance,u
      double precision,allocatable :: rmc(:,:,:),fsite(:,:,:)
! Label averaging: X rows (cut, raw F, restored C, row, fold) and the
! shared estimate of each Poisson site.
      logical average_labels
      integer nx
      integer,allocatable :: xa(:),xf(:)
      double precision e0,empty_debit
      double precision,allocatable :: xcut(:),xraw(:),xres(:),xfin(:),sig(:)
! hard_law=1: one unit per real carrier of an eligible label.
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
! The current weight-line capacity can be smaller than the number
! of flavours of a sector whose cuts failed. It still has zero rows.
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
! One outer event carrier per (fold, FKS map, real flavour).
! The native KL lines supply only the radiation kernel. The outer
! H records cancel the outer S records exactly in N_X and in rmc.
! Include every order, every luminosity and every G replacement.
! Only X supplies Born, virtual, remnant and projected NLO terms.
      do i=1,icontr
         f=ifold_cnt(i)
         s=nFKS(i)
         if (MCExplicitKLSum.and.native_ids(3,i).gt.0) then
            s=event_owner(i)
            if (s.lt.1.or.s.gt.fks_integrated.or.f.lt.1.or.f.gt.nfold)
     $           error stop 'DeltaR: invalid KL owner'
            if (.not.H_event(i).or..not.any(itype(i).eq.[8,9,10,13]))
     $           error stop 'DeltaR: unexpected native KL line'
            do j=1,niproc(i)
               if (parton_iproc(j,i).eq.0d0) cycle
               js=event_flavour(i,j,history_flavours)
               if (js.lt.1.or.js.gt.iproc_save(s)) error stop 'DeltaR: invalid KL flavour'
! The hazard is that of the owner's native rows only.
               if (hard_active) then
                  call hard_counterterm(s,f,native_ids(3,i),js,-parton_iproc(j,i))
                  cycle
               endif
               mc(js,s,f)=mc(js,s,f)-parton_iproc(j,i)
            enddo
            cycle
         endif
         if (f.lt.1.or.f.gt.nfold.or.niproc(i).ne.iproc_save(s))
     $        error stop 'DeltaR: invalid sector or flavour map'
         if (fxfx_delta) then
            if (f.gt.naux.and..not.H_event(i)) error stop 'FxFx Delta: unexpected S term on first-emission list'
            if (H_event(i).and.event_owner(i).ne.s) error stop 'FxFx Delta: wrong H owner'
         endif
         if (itype(i).eq.11.or.itype(i).eq.14)
     $        error stop 'DeltaR: unexpected damped real or separate virtual'
         if (f.le.naux) then
            reference=reference+wgts(1,i)
            norm=norm+abs(wgts(1,i))
            if (itype(i).eq.2.and.is.eq.0) is=i
            do j=1,niproc(i)
               js=eto(j,s)
               if (js.lt.1.or.js.gt.nr) error stop 'DeltaR: no projected flavour'
               nlo(js)=nlo(js)+parton_iproc(j,i)
               if (itype(i).eq.2) born(js)=born(js)+parton_iproc(j,i)
            enddo
         endif
! The FKS-subtracted real of every X fold and Poisson site. The MC
! (12 against 13) and G (4-6 against 8-10) records cancel between S
! and H in the unmerged case. FxFx can give unequal S and H terms.
! Native KL rows enter the hazard only, never N_X. The signed X
! estimate includes ALL outer native terms, even for KL summation.
! Keep the entire X sum above, including this difference, and use the
! real-state H subtraction only for M on both X and Y below. Its G
! replacements carry the same real Sudakov. No extra FxFx factor goes
! on a hazard, a restored credit or its matching debit.
! With deltar_shared > 0 fks_singular keeps the
! S records on the sites; their own event weight remains zero.
         if (share) then
            select case (itype(i))
            case (1,4,5,6,8,9,10,12,13)
               lg=min(fks_i_d(s),fks_j_d(s))
               do j=1,niproc(i)
                  js=eto(j,s)
                  if (js.lt.1.or.js.gt.nr) error stop 'DeltaR: no projected flavour'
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
! Only X folds carry F. Marks on either Poisson list carry W.
! Keep q(s,f) and local_q unchanged in every integrand below.
               first_scale(i)=max(deltar_qcut,continuation_pt(momenta(:,:,i),fks_i_d(s),fks_j_d(s),
     $              deltar_ordering,f.le.naux,local_q))
               first_kind(i)=merge(2,1,f.le.naux)
               if (deltar_running.and.local_q.gt.deltar_qcut) then
                  alpha=g_strong(i)**2/(4d0*pi)
                  if (alpha.le.0d0) error stop 'DeltaR: invalid coupling'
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
            if (.not.MCExplicitKLSum.or.hard_active)
     $           mc(1:niproc(i),s,f)=mc(1:niproc(i),s,f)-parton_iproc(1:niproc(i),i)
         case default
            error stop 'DeltaR: unknown H contribution'
         end select
      enddo
      if (norm.gt.0d0.and.abs(reference-sum(nlo)).gt.1d-9*norm)
     $    error stop 'DeltaR: incomplete native NLO sum'
      if (is.ne.0) then
         if (deposit.le.0d0.or.niproc(is).ne.nr) error stop 'DeltaR: invalid Born carrier'
         s0=nFKS(is)
         f0=ifold_cnt(is)
         deltar_scale_owner=[s0,f0]
         first_scale(is)=deltar_qcut
         if (allocated(deltar_ceiling)) deallocate(deltar_ceiling)
         allocate(deltar_ceiling(nr))
         do ib=1,nr
            jb=etoi(ib,s0)
            if (jb.lt.1.or.jb.gt.niproc(is)) error stop 'DeltaR: empty flavour index'
            deltar_ceiling(ib)=max(deltar_qcut,shower_floor(parton_pdg_uborn(1:2,jb,is)))
         enddo
      endif

! Replace the unweighting groups only after all signed input lines
! have been read. A real carrier (type 1) always has the correct real
! momenta, event owner, scale and colour; the S0 carrier is type 2.
      do i=1,icontr
         unwgt(1:niproc(i),i)=0d0
         group_start(i)=i
         group_members(i)=i
         group_size(i)=1
      enddo
      first_norms=0d0
      first_norms(7)=sum(born)
      first_norms(8)=reference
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
         allocate(radiative(na,ny),hazard(na,ny),strength(na,ny),t(na,ny),h(na,ny))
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
         if (a.ne.na) error stop 'DeltaR: unassigned FKS map'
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
! For a damped complement, prepare both independent Y lists before
! processing the ordinary X folds. All physical records stay in place.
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
               if (deltar_shower_pdf.ne.0.and.f.le.naux.and.r(a).lt.0d0.and.res(a).gt.q0) then
! A negative density of the hard set in R. No hazard, as before.
                  pdf_number(3)=pdf_number(3)+1
                  pdf_weight(3)=pdf_weight(3)-r(a)
               endif
               if (r(a).le.0d0.or.res(a).le.q0.or.born(ib).le.0d0) cycle
               i=leader(s,f)
! Optional resolution variation on massive Q -> Q g. Exclude only
! radiation below the shower gluon threshold from the resolved
! target and hazard. Keep its full contribution in N_X. A failed
! Born retains the entire real measure with its unmodified scale.
               if (deltar_fsr_ptmin.gt.0d0.and.fks_j_d(s).gt.nincoming) then
                  emitter=fks_j_d(s)
                  radiated=fks_i_d(s)
                  if (abs(particle_type_d(s,emitter)).eq.3.and.particle_type_d(s,radiated).eq.8.and.
     $                law(min(emitter,radiated))%mass_angle.gt.0d0) then
                     if (shower_ptorig(momenta(:,:,i),radiated,emitter).lt.deltar_fsr_ptmin) then
                        res(a)=0d0
                        if (f.le.naux) first_norms(20)=first_norms(20)+r(a)
                        cycle
                     endif
                  endif
               endif
! Reject only the ordinary history. A positive Born row whose hard
! PDF lies in the forced region cannot normalize an ordinary hazard.
! A heavy backward parent must also exist at the branching scale.
! Such a history contributes only through the complement, including
! its separate low-scale restoration if that profile is enabled.
               if (is.eq.0) error stop 'DeltaR: positive Born without carrier'
               if (deltar_hf_guard) then
                  unavailable(a)=no_history
                  if (fks_j_d(s).le.nincoming) then
                     unavailable(a)=no_history.or.res(a).lt.backward_threshold(parton_pdg(fks_j_d(s),j,i))
                  endif
                  if (unavailable(a)) cycle
               endif
               if (deltar_running.and.deltar_born_scales) then
                  if (QCDpower(i).ne.QCDpower(is)+2) error stop 'DeltaR: inconsistent power of the coupling'
                  fac(a)=fac(a)*(g_strong(is)/g_strong(i))**QCDpower(is)
                  if (deltar_pdf.and.deltar_shower_pdf.lt.2) fac(a)=fac(a)*spectator_factor(fks_j_d(s),i,j,is)
               endif
! Only the underlying Born sets the first-step cutoff. A flavour
! change may leave a heavy incoming real leg below its threshold.
! Keep that real point. The continuation may freeze that leg, but
! projecting it here would remove a resolved first-order term.
               if (deltar_shower_pdf.ne.0) then
! Without a ratio the history has no hazard and stays entirely in F.
                  pdf_factor=shower_ratio(fks_j_d(s),res(a),i,j,is,jb,cause)
                  if (f.le.naux.and.(fks_j_d(s).le.nincoming.or.deltar_shower_pdf.eq.2)) then
                     pdf_number(cause)=pdf_number(cause)+1
                     pdf_weight(cause)=pdf_weight(cause)+r(a)
                  endif
                  unavailable(a)=any(cause.eq.[2,3])
                  if (.not.unavailable(a)) fac(a)=fac(a)*pdf_factor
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
     $              deltar_screen,pt0,deltar_project.or.deltar_isr_restore,shortfall,
     $              unavailable(lo:hi),projected(lo:hi))
! In X units, the hazard removed by the cap. Save the mass before
! any survival factor is attached. This diagnostic is never an event.
               if (f.le.naux) first_norms(15)=first_norms(15)+shortfall
               if (f.le.naux) pdf_weight(5)=pdf_weight(5)+shortfall
! The complement before any Sudakov weight is a function of the site
! alone: split_real is homogeneous of degree one in (flat, R, M), and
! flat = B vol(f) carries no other X or list dependence.
               if (share) fsite(ib,leg,f)=sum(fin(lo:hi))
               if (hard_active) then
                  gval=law(leg)%density(sites(:,f))
                  do a=lo,hi
                     call collect(a)
                  enddo
               endif
            enddo
            if (f.le.naux) then
! Integrate F in the native MINT measure. Do not add it again on
! the Poisson list. All unresolved R and all of -C stay in N_X.
! A global debit uses survival from the other list. Alternatively
! debit only softer or empty outcomes with the raw complement.
! Then the credited F is the sum of precisely these probabilities
! times the raw F, averaged over the two lists.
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
! Only the ISR profile below is still needed for this row.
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
! Shape C on X only. Freeze the profile coupling at the upper
! endpoint to avoid introducing flavour thresholds in the window.
! Apply the same factor to the credit and the opposite-list debit.
                        if (deltar_isr_shape.ne.0.and.res(a).lt.deltar_pt0) then
                           if (is.le.0) error stop 'DeltaR: ISR restoration without Born carrier'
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
! With label averaging every recorded row has fin = 0 here: its X
! weight is deferred to label_average below.
               base=base-sum(fin)
               do a=1,na
                  if (fin(a).eq.0d0) cycle
                  i=leader(sec(a),f)
                  if (i.eq.0) error stop 'DeltaR: missing real carrier in complement'
                  unwgt(row(a),i)=fin(a)
               enddo
               first_norms(5)=first_norms(5)+sum(fin)
               first_norms(6)=first_norms(6)+sum(abs(fin))
               first_norms(9)=first_norms(9)+sum(max(m-r,0d0))
               first_norms(10)=first_norms(10)+sum(max(m,0d0),mask=r.eq.0d0)
            else
               p=f-naux
               hazard(:,p)=k
               strength(:,p)=y
               t(:,p)=res
            endif
         enddo
! If only real lines exist, the failed Born has no empty event.
! F already contains those lines. A different summation order in
! N_X - F_X can leave a rounding residual with no physical carrier.
         if (.not.average_labels.and.is.eq.0.and.all(itype(1:icontr).eq.1.or.
     $        (MCExplicitKLSum.and.native_ids(3,1:icontr).gt.0))) then
            if (abs(base).gt.1d-9*max(norm,tiny(1d0))) error stop 'DeltaR: finite empty rate without a Born'
            base=0d0
         endif
! Shared folding, rho = deltar_shared. For each coloured leg l split the
! S part u = R - C - F of N_X - F_X with a = g_l/(g_l+rho). In the
! projected Born A_L of list L, replace the X estimate of int a u by
! the Campbell estimate on the sites of the OTHER list L' of leg l:
! E[sum_p a u/g_l] = int a u. deposit (J_B times Z_X, E[Z_X] = 1)
! depends on X only. So A_L still depends only on X and L', and
! E[S k A_L] = E[S k] E[A_L] with E[A_L] unchanged: the radiative
! weight remains (h + S k A_L)/2 of Eq. 49 with the same law. The
! terms a/g <= 1/rho are bounded. Born flavours without a positive
! Born have no first emission and keep their native weights.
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
     $         error stop 'DeltaR: invalid shared folding'
! List 1 sees shift + shared(2) and list 2 shift + shared(1).
! Label averaging adds sum(sig)/2 itself, through w0 and radiative.
            if (average_labels) then
               base=base+shift
            else
               base=base+shift+0.5d0*(shared(1)+shared(2))
               half_diff=half_diff+0.5d0*(shared(2)-shared(1))
            endif
            moved=moved+shift+0.5d0*(shared(1)+shared(2))
            first_norms(19)=first_norms(19)+0.5d0*sum(abs(shift+shared))
         endif
         if (hard_active) call finish_units()
         if (average_labels) then
! Here base = nlo(ib) + shift (X rows deferred). Ends are irrelevant:
! the union in fold order fixes the compete tie rule.
            call label_average(born(ib),base,t,hazard,strength,sig,xcut(:nx),xraw(:nx),xres(:nx),
     $           radiative,w0,xfin(:nx),e0,h,empty_debit)
            first_norms(21)=first_norms(21)+empty_debit
            empty=e0
            neg_survival=0d0
            if (is.eq.0.and.all(itype(1:icontr).eq.1.or.
     $           (MCExplicitKLSum.and.native_ids(3,1:icontr).gt.0))) then
               if (abs(w0).gt.1d-9*max(norm,tiny(1d0))) error stop 'DeltaR: finite empty rate without a Born'
               w0=0d0
            endif
            do idx=1,nx
               if (xfin(idx).eq.0d0) cycle
               i=leader(sec(xa(idx)),xf(idx))
               if (i.eq.0) error stop 'DeltaR: missing real carrier in complement'
               unwgt(row(xa(idx)),i)=xfin(idx)
            enddo
            first_norms(5)=first_norms(5)+sum(xfin(:nx))
            first_norms(6)=first_norms(6)+sum(abs(xfin(:nx)))
         else
            call combine_first(born(ib),base,ends,t,hazard,strength,radiative,w0,h,empty,debit,
     $                         half_diff,deltar_screen,neg_survival,ordered)
            if (deltar_ordered.or.deltar_isr_restore)
     $         first_norms(21)=first_norms(21)+0.5d0*sum(empty)*ordered%no_emission
         endif
         first_norms(16)=first_norms(16)+neg_survival
         first_norms(17)=first_norms(17)+0.5d0*sum(abs(empty))*abs(born(ib))
         if (w0.ne.0d0) then
            if (is.eq.0) error stop 'DeltaR: nonzero empty weight without Born carrier'
            unwgt(ib,is)=w0
         endif
         do p=1,ny
            do a=1,na
               if (radiative(a,p).eq.0d0) cycle
               i=leader(sec(a),p+naux)
               if (i.eq.0) error stop 'DeltaR: missing first-emission carrier'
               unwgt(row(a),i)=radiative(a,p)
            enddo
         enddo
         first_norms(1)=first_norms(1)+w0
         first_norms(2)=first_norms(2)+abs(w0)
         first_norms(3)=first_norms(3)+sum(radiative)
         first_norms(4)=first_norms(4)+sum(abs(radiative))
         first_norms(11)=first_norms(11)+0.5d0*sum(max(-h,0d0))
         first_norms(12)=first_norms(12)+sum(max(-radiative,0d0),mask=h.lt.0d0)
         first_norms(13)=first_norms(13)+0.5d0*sum(empty)*born(ib)
         first_norms(14)=first_norms(14)+0.5d0*sum(h)
         deallocate(unavailable,projected)
         if (average_labels) deallocate(xa,xf,xcut,xraw,xres,xfin,sig)
         deallocate(sec,row,r,m,res,fac,k,y,fin,radiative,hazard,strength,t,h)
      enddo
      do i=1,icontr
         wgts(1,i)=sum(unwgt(1:niproc(i),i))
      enddo
! Shared folding changes this draw's signed sum by moved, a known
! zero-mean difference of two estimates of the same integral. The
! audited NLO is then the shared estimate, so S0 + W + F = NLO stays
! an exact per-draw identity. Without sharing moved is exactly zero.
      first_norms(8)=reference+moved
      first_norms(18)=moved
      signed_w=sum(wgts(1,1:icontr))
      norm=max(norm,abs(moved),sum(abs(wgts(1,1:icontr))),tiny(1d0))
      if (.not.ieee_is_finite(signed_w).or.abs(signed_w-reference-moved).gt.1d-9*norm)
     $    error stop 'DeltaR: lost signed weight'
      if (hard_active) call transport()
! Eq. (36) of the generation-cuts note applies to the *combined* real
! records. Neither the X integral nor any term in the survival product
! or the restoration debit sees the outer measurement.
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
! No proposal at this point: the native term has no W part either.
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
! Add the shared hard remainder to the native rows and append one row
! per real point for the part that belongs to other labels.
      use deltar_hard, only: hard_transport,cells,ncell,exported,real_weight,hard_change,hard_size,
     $     hard_split,hard_audit
      use mint_module, only: hard_norms
      integer n,c,row0,row1
      double precision w(3),check,total,checked,scale
      integer,allocatable :: carrier(:)
      hard_norms=0d0
      if (allocated(hard_split)) deallocate(hard_split)
      allocate(hard_split(3,max_iproc,icontr))
      hard_split=0d0
      total=0d0
      checked=0d0
      scale=0d0
      if (allocated(exported)) deallocate(exported,real_weight)
      allocate(exported(nrow,ncell),real_weight(nrow,ncell),carrier(ncell))
      exported=0d0
      real_weight=0d0
      carrier=0
      do i=1,icontr
         if (first_kind(i).eq.0) cycle
         hard_split(1,1:niproc(i),i)=unwgt(1:niproc(i),i)
      enddo
      do n=1,nunit
         associate(x=>units(n))
         c=x%cell
         if (c.eq.0) error stop 'Hard sum: eligible label without histories'
         call hard_transport(x,w,check)
         if (x%carrier.eq.0) error stop 'Hard sum: missing real carrier'
         unwgt(x%flavour,x%carrier)=unwgt(x%flavour,x%carrier)+(w(1)+w(2))
         exported(x%flavour,c)=exported(x%flavour,c)+w(3)
         real_weight(x%flavour,c)=x%r
         carrier(c)=x%carrier
         hard_split(2:3,x%flavour,x%carrier)=hard_split(2:3,x%flavour,x%carrier)+w(1:2)
         total=total+sum(w)
         checked=checked+check
! The own term cancels in check. If the other histories have almost no
! share, its rounding is larger than their transport.
         scale=scale+sum(abs(w))+1d-4*abs(x%cf)*(abs(x%r)+abs(x%m))
         end associate
      enddo
      if (.not.ieee_is_finite(total).or.abs(total-checked).gt.1d-9*max(scale,tiny(1d0)))
     $    error stop 'Hard sum: transport identity'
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
      hard_change=total
      hard_size=scale
      norm=max(norm,scale,sum(abs(wgts(1,1:icontr))))
      if (abs(sum(wgts(1,1:icontr))-reference-moved-total).gt.1d-9*norm)
     $    error stop 'Hard sum: lost transported weight'
      if (deltar_outer_ptj.gt.0d0) return
      do i=1,icontr
         if (first_kind(i).eq.0) cycle
         do j=1,niproc(i)
            call hard_audit(first_term(i),j,i,first_kind(i),1,unwgt(j,i))
         enddo
      enddo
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

      subroutine outer_partition(empty_carrier,etoi)
      use mint_module, only: outer_norms,fx_passive
      use weight_lines, only: icontr,niproc,unwgt,wgts,parton_pdg,momenta,y_bst,itype,
     $     ifold_cnt,first_kind,first_term,outer_class,parton_pdg_uborn,nFKS
      use deltar_hard, only: hard_audit
      implicit none
      include 'nexternal.inc'
      include 'run.inc'
      include 'cuts.inc'
      integer,intent(in) :: empty_carrier,etoi(:,:)
      integer i,j,jb,cl,slot,band,kind
      logical prev(nexternal),passed,keep
      double precision w,check(6),final(6)
      if (allocated(outer_class)) deallocate(outer_class)
      allocate(outer_class(maxval(niproc(1:icontr)),icontr))
      outer_class=0
      outer_norms=0d0
      final=first_norms(1:6)
! The transported term belongs to the measured rows, not to the audit
! of the native first emission.
      if (hard_active) final(3:6)=0d0
      do i=1,icontr
         prev=.false.
         do j=1,niproc(i)
            w=unwgt(j,i)
            if (w.eq.0d0) cycle
            if (i.eq.empty_carrier) then
               cl=3
               slot=1
! The empty carrier is in projected flavour order, just as in the
! S-event picker. etoi was range-checked when setting deltar_ceiling.
               if (fxfx_delta) then
                  if (fx_projected.eq.0) error stop 'FxFx Delta: missing Born outer cut'
                  passed=fx_projected.eq.1
               else if (deltar_outer_sample.ge.4) then
                  if (hard.le.0d0.or..not.allocated(outer_born)) error stop 'DeltaR: missing outer Born'
                  jb=etoi(j,nFKS(i))
                  call measure(outer_born,parton_pdg_uborn(1:nexternal-1,jb,i),0)
               endif
            else
               if (itype(i).ne.1) error stop 'DeltaR: unexpected outer carrier'
               if (fxfx_delta) then
                  if (.not.allocated(fx_real)) error stop 'FxFx Delta: no outer real cuts'
                  if (fx_real(nFKS(i),ifold_cnt(i)).eq.0) error stop 'FxFx Delta: missing real outer cut'
                  passed=fx_real(nFKS(i),ifold_cnt(i)).eq.1
               else
                  call measure(momenta(:,:,i),parton_pdg(:,j,i),1)
               endif
               cl=merge(1,2,passed)
! Slots are empty, W pass, F pass, W fail, F fail.
               slot=2*cl+first_kind(i)-1
               if (hard_active) then
                  call hard_audit(first_term(i),j,i,first_kind(i),cl,w)
                  final(2*first_kind(i)+1:2*first_kind(i)+2)=final(2*first_kind(i)+1:2*first_kind(i)+2)+[w,abs(w)]
               endif
            endif
            outer_class(j,i)=cl
! For annotated FxFx draws distinguish failing S0 even in sample 0.
            if (fxfx_delta.and.cl.eq.3) outer_class(j,i)=merge(3,4,passed)
            if (fxfx_delta) then
               if (i.eq.empty_carrier) then
                  band=fx_projected
                  kind=1
               else
                  band=fx_real(nFKS(i),ifold_cnt(i))
                  kind=1+first_kind(i)
               endif
               fx_passive(:,kind,band)=fx_passive(:,kind,band)+[w,abs(w)]
            endif
            outer_norms(:,slot)=outer_norms(:,slot)+[w,abs(w)]
! Preserve DRJET and all five preselection audit slots, including
! the full empty measure. Samples 4 and 5 apply the same measurement
! to both multiplicities without changing any radiation integral.
            keep=deltar_outer_sample.eq.0.or.cl.eq.deltar_outer_sample
            if (deltar_outer_sample.ge.4) keep=passed.eqv.(deltar_outer_sample.eq.4)
            if (.not.keep) unwgt(j,i)=0d0
         enddo
         if (deltar_outer_sample.ne.0) wgts(1,i)=sum(unwgt(1:niproc(i),i))
      enddo
! Check the two measures separately before the event selection.
      check=[outer_norms(:,1),outer_norms(:,2)+outer_norms(:,4),outer_norms(:,3)+outer_norms(:,5)]
      if (.not.all(ieee_is_finite(check)).or.maxval(abs(final-check)).gt.
     $    1d-10*max(sum(outer_norms(2,:)),tiny(1d0))) error stop 'DeltaR outer partition lost weight'
      contains
      subroutine measure(p,ids,extra)
! Same light-jet inputs, lab boost and clustering as passcuts. Require
! every Born jet, allowing one unresolved parton only for real records.
! Reuse the decision for adjacent rows with the same jet inputs.
      double precision,intent(in) :: p(0:,:)
      integer,intent(in) :: ids(:),extra
      integer k,njet,nqcd,jet(nexternal)
      logical isjet(nexternal)
      double precision pqcd(0:3,nexternal),pjet(0:3,nexternal),cy,sy
      double precision,parameter :: axis(3)=[0d0,0d0,1d0]
      isjet=.false.
      isjet(1:size(ids))=abs(ids).le.maxjetflavor.or.abs(ids).eq.21
      isjet(:nincoming)=.false.
      if (count(isjet).le.extra) error stop 'DeltaR outer cut requires at least one light Born jet'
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
