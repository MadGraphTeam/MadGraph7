! Controlled process inputs for the production fixed-order driver and FxFx cache.
! Born and real clusterings have distinct renormalisation and factorisation scales.
module fks_phase_space_data
  implicit none
  double precision :: p1_cnt(0:3,7,0:2)=1d0,jac_cnt(0:2)=1d0,p_born(0:3,6)=1d0
  double precision :: p_born_ev(0:3,6)=-1d0,p_born_norad(0:3,6)=-1d0,p_born_coll(0:3,6)=1d0
  double precision :: p_i_fks_cnt(0:3,0:2),p_i_fks_ev(0:3),xi_i_fks_cnt(0:2)=0d0
  double precision :: xi_i_fks_ev=.5d0,y_ij_fks_ev=0d0
end module

module fo_fixture
  implicit none
  integer :: point=1,active_cms=0,nrecords=0
  integer :: sampler_updates=0,fit_updates=0
  double precision :: mu(2)=0d0,record_mu(2,12)=0d0
  integer :: record_kind(12)=0
  logical :: born_cuts=.true.,real_cuts=.true.,coll_cuts=.true.
contains
  subroutine record(kind)
    integer :: kind
    nrecords=nrecords+1
    record_kind(nrecords)=kind
    record_mu(:,nrecords)=mu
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
    use fo_replay, only: fo_shift
    integer :: ndim,config
    double precision :: jac,x(99),phi
    type(fks_phase_space_point) :: phase_space
    phi=fo_shift*2d0*acos(-1d0)
    phase_space%p=dble(point)
    phase_space%p(1,:)=point*(cos(phi)-sin(phi))
    phase_space%p(2,:)=point*(sin(phi)+cos(phi))
    p1_cnt=spread(phase_space%p,3,3)
    p_born=phase_space%p(:,:6)
  end subroutine
  subroutine generate_real_phase_space(ndim,config,jac,x,phase_space)
    integer :: ndim,config
    double precision :: jac,x(99)
    type(fks_phase_space_point) :: phase_space
    call generate_born_contribution(ndim,config,jac,x,phase_space)
  end subroutine
end module

module extra_weights
  logical :: doreweight=.false.
end module

module mint_module
  implicit none
  integer,parameter :: ndimmax=5,nintegrals=6,ndim=5,maxchannels=1
  integer(8) :: fo_points=1,fo_checked=0,fo_rescued=0,fo_unstable=0
  integer :: iconfig=1,ichan=1
  logical :: new_point=.true.,pass_cuts_check=.false.
  logical :: fo_bad_point=.false.
  logical :: fo_frozen=.false.,vs_vcomp=.false.,vs_ratio_set=.false.
  double precision :: virt_wgt_mint(0:1)=0d0,born_wgt_mint(0:1)=0d0
end module

program check_fo_scales
  use fo_stability, only: checked_sigint
  use fo_fixture
  use mint_module
  implicit none
  include 'run.inc'
  integer :: ini_fin_fks(1),nndim,i_fks,j_fks,nfksprocess,i,mode,ip,ie,merge_mode,n_expected
  common/fks_channels/ini_fin_fks
  common/tosigint/nndim
  common/fks_indices/i_fks,j_fks
  common/c_nfksprocess/nfksprocess
  character*4 :: abrv
  common/to_abrv/abrv
  logical :: pineappl,use_evpr
  common/for_pineappl/pineappl
  common/to_use_evpr/use_evpr
  double precision :: answer,f(nintegrals),xx(ndimmax),expected
  character(len=8) :: sampling
  call get_command_argument(1,sampling)
  fo_frozen=sampling=='frozen'
  ini_fin_fks=1
  nndim=5
  i_fks=7
  j_fks=1
  nfksprocess=1
  abrv='all '
  pineappl=.false.
  use_evpr=.true.
  do_rwgt_scale=.false.
  do_rwgt_pdf=.false.
  xx=0.5d0
  do ie=0,1
    use_evpr=ie.eq.1
    do mode=0,7
      born_cuts=btest(mode,0)
      real_cuts=btest(mode,1)
      coll_cuts=btest(mode,2)
      do ip=1,2
        point=ip
        do merge_mode=0,1
          ickkw=3*merge_mode
          nrecords=0
          sampler_updates=0
          fit_updates=0
          answer=checked_sigint(xx,1d0,0,f)
          if (sampler_updates/=merge(0,1,fo_frozen)) error stop 'unexpected integer grid update'
          if (fit_updates/=merge(0,1,fo_frozen)) error stop 'unexpected virtual fit update'
          do i=1,nrecords
            expected=99d0
            if (ickkw.eq.3) then
              expected=10d0*point
              if (record_kind(i).eq.6) expected=40d0*point
            endif
            if (maxval(abs(record_mu(:,i)-expected)).gt.1d-12) then
              print *, 'Wrong contribution scales:',record_kind(i),record_mu(:,i),'expected',expected
              error stop 'fixed-order FxFx contribution scales'
            endif
          enddo
          n_expected=4*merge(1,0,born_cuts)+merge(1,0,real_cuts) &
                     +merge(1,0,coll_cuts.or.(use_evpr.and.born_cuts))
          ! Check the scales on both evaluations, but update the fit and grid once.
          if (nrecords.ne.2*n_expected) error stop 'wrong records'
        enddo
      enddo
    enddo
  enddo
  print *, 'PASS fixed-order FxFx counterevent scales'
end program

subroutine cluster_and_reweight(iproc,sud,expanded,nren,ren,fac,matching,for_mc)
  use fo_fixture
  implicit none
  integer :: iproc,nren,matching(7)
  double precision :: sud,expanded,ren(0:7),fac
  logical :: for_mc
  nren=1
  sud=0.8d0
  expanded=-0.2d0
  ren=0d0
  ren(0)=80d0
  ren(1)=10d0*point
  if (iproc.gt.0) ren(1)=40d0*point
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
  if (any(p/=dble(point))) error stop 'rotated scale input'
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
  if (any(p/=dble(point))) error stop 'rotated cut input'
  rwgt=1d0
  passcuts=born_cuts
  if (active_cms.eq.-100) passcuts=real_cuts
  if (active_cms.eq.1) passcuts=coll_cuts
end function

subroutine fill_MC_integer
  use fo_fixture
  sampler_updates=sampler_updates+1
end subroutine
subroutine virt_surrogate_fit_point
  use fo_fixture
  fit_updates=fit_updates+1
end subroutine
subroutine compute_born_buffered
  use fo_fixture
  call record(1)
end subroutine
subroutine compute_nbody_noborn_buffered
  use fo_fixture
  call record(2)
end subroutine
subroutine compute_soft_counter_term_buffered(replace)
  use fo_fixture
  double precision :: replace
  call record(3)
end subroutine
subroutine compute_soft_collinear_counter_term_buffered(replace)
  use fo_fixture
  double precision :: replace
  call record(4)
end subroutine
subroutine compute_collinear_counter_term_buffered(replace)
  use fo_fixture
  double precision :: replace
  call record(5)
end subroutine
subroutine compute_real_emission_buffered(p,prob)
  use fo_fixture
  double precision :: p(0:3,7),prob
  call record(6)
end subroutine

subroutine setup_ini_fin_fks_map(map)
  integer :: map(0:2,0:1)
  map=1
end subroutine
subroutine get_MC_integer(index,nmax,picked,vol)
  integer :: index,nmax,picked
  double precision :: vol
  picked=1
  vol=1d0
end subroutine
subroutine get_born_nfksprocess(a,b)
  integer :: a,b
  b=a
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
