! Controlled process inputs for the production fixed-order driver and FxFx cache.
! Born and real clusterings have distinct renormalisation and factorisation scales,
! which depend on the FKS configuration but not on the momenta: these are the same
! for all of them.
module fo_fixture
  implicit none
  integer,parameter :: born=1,nbody=2,soft=3,softcoll=4,coll=5,real_event=6,real_me=7
  integer :: point=1,active_cms=0,pick=1
  double precision :: mu(2)=0d0
  logical :: born_cuts=.true.,real_cuts=.true.,coll_cuts=.true.
  integer :: records(7,4)=0,enhanced(3,4)=0
contains
  double precision function born_scale(ifks)
    integer :: ifks
    include 'nexternal.inc'
    include 'fks_info.inc'
    born_scale=10d0*born_fks_map_d(ifks)+point
  end function
  double precision function real_scale(ifks)
    integer :: ifks
    real_scale=100d0*ifks+point
  end function
  subroutine record(kind)
    integer :: kind,nfksprocess
    double precision :: expected
    common/c_nfksprocess/nfksprocess
    include 'run.inc'
    records(kind,nfksprocess)=records(kind,nfksprocess)+1
    expected=99d0
    if (ickkw.eq.3) then
      expected=born_scale(nfksprocess)
      if (kind.eq.real_event.or.kind.eq.real_me) expected=real_scale(nfksprocess)
    endif
    if (maxval(abs(mu-expected)).gt.1d-12) then
      print *, 'Wrong contribution scales: kind',kind,'FKS configuration', &
        nfksprocess,'scales',mu,'expected',expected
      error stop 'fixed-order FxFx contribution scales'
    endif
  end subroutine
end module

module fks_phase_space
  use fks_phase_space_data
  implicit none
  type born_fixture
    logical :: valid=.false.
  end type
  type fks_phase_space_point
    double precision :: p(0:3,7)=1d0
    type(born_fixture) :: born
  end type
contains
  subroutine generate_born_contribution(ndim,config,jac,x,phase_space)
    use fo_fixture, only: point
    integer :: ndim,config
    double precision :: jac,x(99)
    type(fks_phase_space_point) :: phase_space
    phase_space%p=dble(point)
    p1_cnt=dble(point)
    p_born=dble(point)
    p_born_coll=dble(point)
    p_born_ev=dble(point)
    p_born_norad=dble(point)
  end subroutine
  subroutine generate_real_phase_space(ndim,config,jac,x,phase_space)
    integer :: ndim,config
    double precision :: jac,x(99)
    type(fks_phase_space_point) :: phase_space
    call generate_born_contribution(ndim,config,jac,x,phase_space)
  end subroutine
  subroutine draw_schannel_order(config)
    ! One order only: nothing to draw
    integer :: config
  end subroutine
  subroutine initialize_fks_phase_space(config)
    integer :: config
    error stop 'no cohort in this test'
  end subroutine
  subroutine restore_fks_phase_space(phase_space)
    type(fks_phase_space_point) :: phase_space
    error stop 'no cohort in this test'
  end subroutine
end module

module weight_lines
  integer :: icontr=0
  logical :: nonfinite_contribution=.false.
end module

module extra_weights
  logical :: doreweight=.false.
end module

module mint_module
  implicit none
  integer,parameter :: ndimmax=5,nintegrals=6
  integer :: iconfig=1,ichan=1
  logical :: new_point=.true.,pass_cuts_check=.false.
  logical :: vs_vcomp=.false.,vs_ratio_set=.false.
  double precision :: virt_wgt_mint(0:1)=0d0,born_wgt_mint(0:1)=0d0
  double precision :: virtual_fraction(1)=1d0
  integer :: virtual_class=1
contains
  subroutine fo_MC_integer(this_dim,niint,iint,vol)
    use fo_fixture, only: pick
    integer :: this_dim,niint,iint
    double precision :: vol
    if (pick.gt.niint) error stop 'wrong number of FKS sectors'
    iint=pick
    vol=1d0/niint
  end subroutine
end module

! The prefetch of the virtual (driver_mintFO.f) is off here: the scales are
! those of the integrand
logical function fo_virtual_prefetch_on()
  fo_virtual_prefetch_on=.false.
end function

double precision function virtual_decision_uniform()
  error stop 'the virtual is not prefetched here'
end function

subroutine fo_virtual_request(nfks_born,iclass,p_born)
  integer :: nfks_born,iclass
  double precision :: p_born(0:3,*)
  error stop 'the virtual is not prefetched here'
end subroutine

program check_fo_scales
  use fo_fixture
  use mint_module
  implicit none
  include 'nexternal.inc'
  include 'run.inc'
  include 'fks_info.inc'
  integer :: ini_fin_fks(1),nndim,i_fks,j_fks,nfksprocess,mode,ip,ie,merge_mode,i,npicks
  common/fks_channels/ini_fin_fks
  common/tosigint/nndim
  common/fks_indices/i_fks,j_fks
  common/c_nfksprocess/nfksprocess
  integer :: real_channel_type,iextra_cnt,isplitorder_born,isplitorder_cnt
  common/c_real_channel_type/real_channel_type
  common/c_extra_cnt/iextra_cnt,isplitorder_born,isplitorder_cnt
  character*4 :: abrv
  common/to_abrv/abrv
  logical :: pineappl,use_evpr,picked(4),borns(4)
  common/for_pineappl/pineappl
  common/to_use_evpr/use_evpr
  double precision :: sigint,answer,f(nintegrals),xx(ndimmax)
  integer :: expected(7,4),expected_enhanced(3,4)
  external sigint
  ini_fin_fks=0
  nndim=5
  i_fks=7
  j_fks=1
  nfksprocess=1
  real_channel_type=0
  iextra_cnt=0
  abrv='all '
  pineappl=.false.
  do_rwgt_scale=.false.
  do_rwgt_pdf=.false.
  xx=0.5d0
  npicks=4
  if (has_physical_fks_classes) npicks=2
  do ie=0,1
    use_evpr=ie.eq.1
    do mode=0,7
      born_cuts=btest(mode,0)
      real_cuts=btest(mode,1)
      coll_cuts=btest(mode,2)
      do ip=1,2
        point=ip
        do pick=1,npicks
          ! The configurations and Born rows of this pick: a grouped output
          ! has all rows of an FKS topology at once.
          if (has_physical_fks_classes) then
            picked=fks_topology_d.eq.pick
            borns=[(any(born_fks_config_d.eq.i),i=1,4)]
          else
            picked=[(i.eq.pick,i=1,4)]
            borns=[(i.eq.born_fks_map_d(pick),i=1,4)]
          endif
          expected=0
          if (born_cuts) then
            where (borns) expected(born,:)=1
            where (borns) expected(nbody,:)=1
            where (picked) expected(soft,:)=1
            where (picked) expected(softcoll,:)=1
          endif
          if (coll_cuts.or.(use_evpr.and.born_cuts)) then
            where (picked) expected(coll,:)=1
          endif
          if (real_cuts) then
            where (picked) expected(real_event,:)=1
            where (picked) expected(real_me,:)=1
          endif
          ! The multi-channel factor of the n-body part (1), the real (2) and
          ! the counterterms (3), also when only the collinear one passes.
          expected_enhanced(1,:)=expected(nbody,:)
          expected_enhanced(2,:)=expected(real_event,:)
          expected_enhanced(3,:)=max(expected(soft,:),expected(coll,:))
          do merge_mode=0,1
            ickkw=3*merge_mode
            records=0
            enhanced=0
            pass_cuts_check=.false.
            answer=sigint(xx,1d0,0,f)
            if (any(records.ne.expected)) error stop 'wrong records'
            if (any(enhanced.ne.expected_enhanced)) &
              error stop 'wrong multi-channel factors'
            if (pass_cuts_check.neqv.any(expected.gt.0)) &
              error stop 'wrong pass_cuts_check'
            ! The prefetch pass asks for the same real matrix elements.
            records=0
            call fo_prefetch_draw(xx,1d0,.true.)
            if (any(records(real_me,:).ne.expected(real_me,:))) &
              error stop 'wrong prefetch'
          enddo
        enddo
      enddo
    enddo
  enddo
  print *, 'PASS fixed-order FxFx counterevent scales'
end program

subroutine cluster_and_reweight(iproc,sud,expanded,nren,ren,fac,matching,for_mc)
  use fo_fixture
  implicit none
  integer :: iproc,nren,matching(7),nfksprocess
  common/c_nfksprocess/nfksprocess
  double precision :: sud,expanded,ren(0:7),fac
  logical :: for_mc
  nren=1
  sud=0.8d0
  expanded=-0.2d0
  ren=0d0
  ren(0)=80d0
  ren(1)=born_scale(nfksprocess)
  if (iproc.gt.0) ren(1)=real_scale(iproc)
  fac=ren(1)
  matching=1
end subroutine

logical function momenta_equal(a,b)
  implicit none
  double precision :: a(0:3,7),b(0:3,7)
  momenta_equal=all(a.eq.b)
end function

subroutine set_alphaS(p)
  use fo_fixture
  implicit none
  double precision :: p(0:3,7),fac(2),ren(0:7)
  integer :: nren
  common/c_FxFx_scales/fac,ren,nren
  include 'run.inc'
  mu=99d0
  if (ickkw.eq.3) mu=[ren(1),fac(1)]
end subroutine

subroutine set_cms_stuff(which)
  use fo_fixture
  integer :: which
  active_cms=which
end subroutine

logical function passcuts(p,rwgt)
  use fo_fixture
  double precision :: p(0:3,7),rwgt
  rwgt=1d0
  passcuts=born_cuts
  if (active_cms.eq.-100) passcuts=real_cuts
  if (active_cms.eq.1) passcuts=coll_cuts
end function

subroutine include_multichannel_enhance_buffered(kind,amp2,ev_amp2,norad_amp2)
  use fo_fixture
  implicit none
  integer :: kind,nfksprocess
  double precision :: amp2(*),ev_amp2(*),norad_amp2(*)
  common/c_nfksprocess/nfksprocess
  enhanced(kind,nfksprocess)=enhanced(kind,nfksprocess)+1
end subroutine

subroutine compute_born_buffered
  use fo_fixture
  call record(born)
end subroutine
subroutine compute_nbody_noborn_buffered
  use fo_fixture
  call record(nbody)
end subroutine
subroutine compute_soft_counter_term_buffered
  use fo_fixture
  call record(soft)
end subroutine
subroutine compute_soft_collinear_counter_term_buffered
  use fo_fixture
  call record(softcoll)
end subroutine
subroutine compute_collinear_counter_term_buffered
  use fo_fixture
  call record(coll)
end subroutine
subroutine compute_real_emission_buffered
  use fo_fixture
  call record(real_event)
end subroutine
subroutine smatrix_real_amp_frame
  use fo_fixture
  call record(real_me)
end subroutine

subroutine get_born_nfksprocess(a,b)
  implicit none
  integer :: a,b
  include 'nexternal.inc'
  include 'fks_info.inc'
  b=born_fks_map_d(a)
end subroutine
subroutine reject_nonfinite_point(f,rejected)
  use mint_module, only: nintegrals
  double precision :: f(nintegrals)
  logical :: rejected
  rejected=.false.
end subroutine
subroutine update_vegas_x(xx,x)
  double precision :: xx(5),x(99)
  x=0.5d0
end subroutine
subroutine get_wgt_nbody(sig)
  double precision :: sig
  sig=1d0
end subroutine
subroutine get_wgt_no_nbody(sig)
  double precision :: sig
  sig=1d0
end subroutine
subroutine fill_mint_function(f)
  use mint_module, only: nintegrals
  double precision :: f(nintegrals)
  f=1d0
end subroutine
