program check_rwgt_dynamical_scales
  ! reweight_xsec_events computes the scales of the dynamical scale
  ! choices after the first one from the momenta of each contribution.
  ! It decodes them from the reweighting lines and must use the momenta
  ! at which the run set the scales of the first choice: the real-emission
  ! ones for the real emission and the MC terms (types 1, 11, 12, 13),
  ! the Born-type ones otherwise. fill_rwgt_lines (fks_singular.f) writes
  ! the lines of an S and of an H event; fill_wgt_info_from_rwgt_lines and
  ! set_mu_central (reweight_xsec_events.f) read them back. The scale
  ! functions are stand-ins (check_rwgt_dynamical_scales_stubs.f): muR is
  ! the sum of the final-state energies, muF(1) half of it.
  !   S event: Born, (1-P)R, MC term, and the artificial Born of
  !            special_check_SoftSing without momenta, which keeps its
  !            central scales
  !   H event: real emission, G-function replacement, MC term
  use weight_lines
  use extra_weights, only: n_ctr_found,dyn_scale
  implicit none
  include 'nexternal.inc'
  include 'genps.inc'
  include 'nFKSconfigs.inc'
  integer iproc_save(fks_configs),eto(maxproc,fks_configs), &
       etoi(maxproc,fks_configs),maxproc_found
  common/cproc_combination/iproc_save,eto,etoi,maxproc_found
  logical Hevents
  common/SHevents/Hevents
  integer,external :: check_scale_choice
  integer,parameter :: ncontr(2)=[4,3]
  integer,parameter :: types(4,2)=reshape([2,11,12,2, 1,8,13,0],[4,2])
  double precision,parameter :: central(2)=[2d4,3d4]
  double precision born(0:3,nexternal),cnt(0:3,nexternal),real(0:3,nexternal), &
       empty(0:3,nexternal),expected(0:3,nexternal),mu2(2),mu
  integer ev,i
  logical artificial

  ! final-state energies 80 (Born), 82 (soft counter-event), 100 (real)
  born=reshape([ 50d0,0d0,0d0, 50d0,  50d0,0d0,0d0,-50d0, &
                 40d0,10d0,0d0, 38d0,  40d0,-10d0,0d0,-38d0, 0d0,0d0,0d0,0d0], &
               [4,nexternal])
  cnt=born
  cnt(:,3)=[42d0,0d0,10d0,38d0]
  real=born
  real(:,3)=[45d0,10d0,0d0,40d0]
  real(:,4)=[30d0,-18d0,0d0,-24d0]
  real(:,5)=[25d0,8d0,0d0,-16d0]
  empty=0d0
  empty(0,1)=-99d0

  dyn_scale(0)=2
  dyn_scale(1)=-1
  dyn_scale(2)=3
  call check_set_scale_choice(dyn_scale(1))
  iproc_save(1)=1
  eto(1,1)=1
  etoi(1,1)=1
  call allocate_weight_lines(nexternal)
  do ev=1,2
    call weight_lines_allocated(nexternal,ncontr(ev),1,1)
    icontr=ncontr(ev)
    group_size(:)=0
    do i=1,icontr
      itype(i)=types(i,ev)
      if (ev.eq.1) then
        momenta_m(:,:,1,i)=born
      else
        momenta_m(:,:,1,i)=cnt
      endif
      momenta_m(:,:,2,i)=real
      nFKS(i)=1
      event_nFKS(i)=0
      native_ids(:,i)=0
      wgt(:,i)=[dble(i),0d0,0d0]
      wgt_ME_tree(:,i)=0d0
      bjx(:,i)=0.1d0
      scales2(:,i)=[1d4,central]
      g_strong(i)=1.2d0
      orderstag(i)=1
      QCDpower(i)=2
      parton_pdg(:,1,i)=[2,-2,11,-11,21]
      parton_pdg_uborn(:,1,i)=[2,-2,11,-11,21]
      parton_iproc(1,i)=1d0
      bias_wgt(i)=1d0
      unwgt(1,i)=1d0
      call add_group_member(1,i)
    enddo
    if (ev.eq.1) then
      momenta_m(:,:,2,1)=-99d0
      momenta_m(:,:,:,4)=-99d0
      momenta_m(:,:,1,4)=empty
    endif
    call pack_contribution_groups
    icontr_picked=1
    iproc_picked=1
    Hevents=ev.eq.2
    call fill_rwgt_lines

    ! the reweighting program starts from the lines alone
    momenta=0d0
    momenta_m=0d0
    scales2=0d0
    itype=0
    call fill_wgt_info_from_rwgt_lines
    if (icontr.ne.ncontr(ev) .or. n_ctr_found.ne.ncontr(ev)) &
         error stop 'wrong number of contributions read'
    do i=1,icontr
      if (itype(i).ne.types(i,ev)) error stop 'wrong type read'
      artificial=ev.eq.1 .and. i.eq.4
      if (any(itype(i).eq.[1,11,12,13])) then
        expected=real
      elseif (artificial) then
        expected=empty
      elseif (ev.eq.1) then
        expected=born
      else
        expected=cnt
      endif
      if (any(momenta(:,:,i).ne.expected)) then
        write(*,*) 'event',ev,'contribution',i,'type',itype(i)
        error stop 'wrong momenta for the dynamical scales'
      endif
      call set_mu_central(i,1,mu2(1),mu2(2))
      if (any(abs(mu2/central-1d0).gt.1d-7)) error stop 'wrong central scales'
      call set_mu_central(i,2,mu2(1),mu2(2))
      if (check_scale_choice().ne.dyn_scale(1)) &
           error stop 'dynamical_scale_choice not restored'
      if (artificial) then
        if (any(abs(mu2/central-1d0).gt.1d-7)) &
             error stop 'a contribution without momenta lost its central scales'
      else
        mu=sum(expected(0,3:nexternal))
        if (abs(mu2(1)/mu**2-1d0).gt.1d-12 .or. &
            abs(mu2(2)/(mu/2d0)**2-1d0).gt.1d-12) then
          write(*,*) 'event',ev,'contribution',i,'type',itype(i),'scales',sqrt(mu2)
          error stop 'wrong scales of the second dynamical scale choice'
        endif
      endif
    enddo
  enddo
  write(*,*) 'PASS rwgt dynamical scales'
end program
