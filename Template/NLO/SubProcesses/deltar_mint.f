      module deltar_mint
! Adapter between MG7's grouped central weights and an independent
! shower trial. No proposal density, new MC counterterm or veto on the
! output shower is implied by the trial.
      use iso_c_binding
      use iso_fortran_env, only: int64
      use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
      use deltar_pairing, only: redistribute,resolution,damping_factor,guard_trial
      implicit none
      private
      public deltar_check,deltar_apply,deltar_report
      integer(int64) :: ntested=0,npaired=0,nmarked=0,ncapped=0
      integer(int64) :: nempty=0,ntrial=0,nretry=0,nguarded=0,nexcluded=0
      interface
         integer(c_int) function mg7_deltar_available() bind(C)
            import c_int
         end function
         integer(c_int) function mg7_deltar_first_v2(n,ids,col,p,
     $        beams,start,nt,seeds,pt,forced_pt_max) bind(C)
            import c_int,c_double
            integer(c_int),value :: n,nt
            real(c_double),value :: start
            integer(c_int),intent(in) :: ids(*),col(2,*),seeds(*)
            real(c_double),intent(in) :: p(4,*),beams(2)
            real(c_double),intent(out) :: pt(*),forced_pt_max
         end function
      end interface
      contains
      subroutine deltar_check()
      use process_module, only: qed_matching
      use FKSParams, only: MCSubtractionAtFixedFlow
      implicit none
      include 'run.inc'
      character*7 event_norm
      common /event_normalisation/event_norm
      if (deltar_mode.eq.0) return
      if (deltar_mode.lt.1.or.deltar_mode.gt.3.or.
     $    deltar_profile.lt.0.or.deltar_profile.gt.1.or.
     $    (.not.deltar_damping.and.deltar_profile.ne.0).or.
     $    deltar_trials.lt.1.or.deltar_qfactor.le.0d0.or.
     $    .not.ieee_is_finite(deltar_qfactor).or.
     $    .not.all([deltar_strength,deltar_cap].ge.0d0.and.
     $             [deltar_strength,deltar_cap].le.1d0))
     $   error stop 'DeltaR: invalid run parameters'
      if (.not.mcatnlo_delta.or.shower_mc.ne.'PYTHIA8'.or.
     $    any(lpp.ne.1).or.qed_matching.or.
     $    (ickkw.ne.0.and..not.(fxfx_delta.and.ickkw.eq.3.and.deltar_mode.eq.3)).or.
     $    any(nb_proton.ne.1).or.any(nb_neutron.ne.0))
     $   error stop 'DeltaR needs unmerged pp QCD MC@NLO-Delta with PYTHIA8'
      if (.not.MCSubtractionAtFixedFlow)
     $   error stop 'DeltaR requires fixed flow'
      if (store_rwgt_info.or.do_rwgt_scale.or.do_rwgt_pdf.or.
     $    event_norm.eq.'bias'.or.flavour_bias(2).ne.1)
     $   error stop 'DeltaR supports nominal equal-magnitude weights only'
! Mode 3 evaluates its first emission inside MG. It never draws a
! forward-trial mark and does not require the linked shower library.
      if (deltar_mode.eq.3) return
      if (mg7_deltar_available().ne.1)
     $   error stop 'DeltaR: rebuild with DELTAR_PYTHIA8 pointing to the shower installation'
      write(*,*) 'MG7_DELTAR mode, strength, cap, trials:',
     $     deltar_mode,deltar_strength,deltar_cap,deltar_trials
      write(*,*) 'MG7_DELTAR damping, qfactor:',
     $     deltar_damping,deltar_qfactor
      write(*,*) 'MG7_DELTAR profile, threshold guard:',
     $     deltar_profile,deltar_guard
      if (.not.deltar_guard)
     $     write(*,*) 'WARNING: forced branches may mark DeltaR trials'
      end subroutine

      subroutine deltar_apply(born,xbjrk,valid)
      use mint_module, only: imode,ndim,ifold,envelope_padding
      use scale_module, only: born_flow_picked,emsca_S_hard,scaleMCcut
      use mc_native_context, only: history_flavours
      use weight_lines
      implicit none
      include 'nexternal.inc'
      include 'genps.inc'
      include 'nFKSconfigs.inc'
      include 'fks_info.inc'
      include 'run.inc'
      double precision,intent(in) :: born(0:3,nexternal-1),xbjrk(2)
      logical,intent(in) :: valid
      integer iproc_save(fks_configs),eto(maxproc,fks_configs),
     $     etoi(maxproc,fks_configs),maxproc_found
      common/cproc_combination/iproc_save,eto,etoi,maxproc_found
      integer,parameter :: nb=nexternal-1
      integer :: i,j,k,is,js,ib,ij,sector,n,lc,rc,src,fold,outer_row
      integer :: jpart(7,-nexternal+3:2*nexternal-3),ids(nb),
     $     col(2,nb),seeds(deltar_trials)
      integer,allocatable :: owner(:),row(:)
      double precision,allocatable :: h(:),q(:),damping(:)
      double precision :: p(0:3,nb),boost,plus(nb),minus(nb),pt(deltar_trials),
     $     start,r,cap,u,overlap,moved,ceiling,s,qh,kt,forced_pt_max,row_cap
      double precision,external :: ran2

! There is a single S group with one row per Born flavour.
      deltar_scale_owner=0
      if (allocated(deltar_ceiling)) deallocate(deltar_ceiling)
      if (allocated(deltar_keep)) deallocate(deltar_keep)
      if (deltar_mode.eq.1.and.imode.ne.2) return
      if (deltar_mode.eq.2.and.deltar_strength.eq.0d0.and.
     $    deltar_cap.eq.0d0) return
      if (icontr.eq.0.or.born_flow_picked.le.0.or..not.valid) return
      if (any(xbjrk.le.0d0).or.any(xbjrk.ge.1d0)) return
      is=0
      do i=1,icontr
         if (H_event(i).or.group_size(i).eq.0) cycle
         if (is.ne.0) error stop 'DeltaR: ambiguous summed S group'
         is=i
      enddo
      if (is.eq.0) return
! Move the usual conditional fold/sector draw ahead of unweighting.
! Store its owner with the sampled point, including its dipole limits.
      if (.not.any(itype(:icontr).eq.2)) return
! Keep explicit identity coefficients in a zero-strength diagnostic
! file without consuming any random draws for scales or trials.
      if (deltar_mode.eq.1) then
         allocate(deltar_keep(maxval(niproc(:icontr)),icontr))
         deltar_keep=1d0
         if (deltar_strength.eq.0d0.and.deltar_cap.eq.0d0) return
      endif
      call pick_S_scale_owner(product(ifold(:ndim)),src,fold,.true.)
      if (src.eq.0) return
      deltar_scale_owner=[src,fold]
      start=emsca_S_hard(src,fold)
      if (.not.ieee_is_finite(start).or.start.le.0d0)
     $     error stop 'DeltaR: invalid Born shower scale'
      call fill_icolor_S(born_flow_picked,jpart,lc)
      col=jpart(4:5,1:nb)
! The incoming momenta are fixed by the beam fractions. Boost the
! finals in light-cone coordinates to avoid cancellation at large y.
      boost=sqrt((xbjrk(1)*ebeam(1))/(xbjrk(2)*ebeam(2)))
      plus=0.5d0*boost*(born(0,:)+born(3,:))
      minus=0.5d0*(born(0,:)-born(3,:))/boost
      p=born
      p(0,:)=plus+minus
      p(3,:)=plus-minus
      p(0,1:2)=xbjrk*ebeam
      p(3,1:2)=p(0,1:2)*[1d0,-1d0]
      r=deltar_strength
      cap=deltar_cap
      if (cap.gt.0d0) then
         allocate(deltar_ceiling(niproc(is)))
         deltar_ceiling=0d0
      endif
      if (memory_enabled) call budget_weight_lines(nexternal,max_contr,
     $     max_wgt,max_iproc,born_spread_fold_capacity,.false.)
      n=sum(niproc(1:icontr),mask=H_event(1:icontr)
     $     .and.group_size(1:icontr).gt.0)
      if (n.eq.0) return
      allocate(h(n),q(n),owner(n),row(n),damping(n))
      damping=1d0
      do js=1,niproc(is)
         s=unwgt(js,is)
         if (s.eq.0d0) cycle
         ntested=ntested+1
         ib=etoi(js,nFKS(is))
         if (ib.lt.1.or.ib.gt.niproc(is))
     $      error stop 'DeltaR: missing S flavour'
         ids=parton_pdg_uborn(1:nb,ib,is)
! A hard row can only pair with its own underlying Born flavour.
! Grouped owners already contain the FKS partitions and PDF weights.
         n=0
         do i=1,icontr
            if (.not.H_event(i).or.group_size(i).eq.0) cycle
            sector=event_owner(i)
            if (sector.gt.FKS_INTEGRATED) cycle
            if (HAS_PHYSICAL_FKS_CLASSES.and.
     $          BORN_FLAVOR_INDEX_D(sector).ne.born_flavor_class(is))
     $          cycle
            ij=fks_i_d(sector)
            kt=resolution(momenta(:,:,i),ij,fks_j_d(sector))
            if (.not.ieee_is_finite(kt).or.kt.le.0d0) cycle
            qh=max(scaleMCcut,deltar_qfactor*kt)
            if (qh.ge.start) cycle
            do j=1,niproc(i)
               if (sign(1d0,s)*unwgt(j,i).ge.0d0) cycle
! The H weight already contains the sum over native histories.
! Project its event owner's luminosity row exactly as for the outer
! sector's S terms. A native Born can have a different flavour and
! different momenta and must not determine this association.
               outer_row=event_flavour(i,j,history_flavours)
               if (outer_row.gt.iproc_save(sector))
     $            error stop 'DeltaR: invalid outer flavour index'
               if (eto(outer_row,sector).ne.js) cycle
               n=n+1
               owner(n)=i
               row(n)=j
               h(n)=unwgt(j,i)
               q(n)=qh
! Use the raw resolution, not the floored threshold. Both the transfer
! and the optional ceiling must vanish in the unresolved limit.
               if (deltar_damping)
     $            damping(n)=damping_factor(kt,start,deltar_profile)
            enddo
         enddo
         if (n.eq.0) cycle
         npaired=npaired+1
         do k=1,deltar_trials
            seeds(k)=1+int(ran2()*899999998d0)
         enddo
         rc=mg7_deltar_first_v2(nb,ids,col,p,ebeam,start,
     $        deltar_trials,seeds,pt,forced_pt_max)
         if (rc.eq.2) then
            nretry=nretry+1
            cycle
         endif
         if (rc.ne.0) error stop 'DeltaR: shower failure'
         ntrial=ntrial+deltar_trials
         nempty=nempty+count(pt.eq.0d0)
         row_cap=cap
         if (deltar_guard) then
            if (forced_pt_max.gt.0d0) nguarded=nguarded+1
            nexcluded=nexcluded+count(pt.gt.0d0.and.pt.le.forced_pt_max)
            call guard_trial(pt,forced_pt_max,row_cap)
         endif
         if (maxval(pt).gt.minval(q(:n))) nmarked=nmarked+1
         u=0d0
         if (cap.gt.0d0) u=ran2()
         call redistribute(s,h(:n),q(:n),pt,r,row_cap,u,ceiling,
     $        overlap,moved,damping(:n))
         if (ceiling.gt.0d0) then
            deltar_ceiling(js)=ceiling
            ncapped=ncapped+1
         endif
         if (deltar_mode.eq.2) then
! Train on the original absolute integrand, including the possibility
! of an empty trial, even when this particular trial cancels completely.
            if (imode.eq.1) envelope_padding=envelope_padding+2*moved
            unwgt(js,is)=s
            do k=1,n
               unwgt(row(k),owner(k))=h(k)
            enddo
         elseif (allocated(deltar_keep)) then
! Sample unmodified Delta. This also observes histories which have
! exactly zero probability in the controlled unweighted output.
            deltar_keep(js,is)=s/unwgt(js,is)
            do k=1,n
               i=owner(k)
               j=row(k)
               deltar_keep(j,i)=h(k)/unwgt(j,i)
            enddo
         endif
      enddo
      end subroutine

      subroutine deltar_report()
      implicit none
      write(*,'(a,7(1x,i0))')
     $ 'MG7_DELTAR rows pairs marked capped trials empty retries',
     $ ntested,npaired,nmarked,ncapped,ntrial,nempty,nretry
      write(*,'(a,2(1x,i0))')
     $ 'MG7_DELTAR guarded rows excluded trials',nguarded,nexcluded
      end subroutine
      end module deltar_mint
