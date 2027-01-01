! The steps of test_soft_col_limits.f with a matrix element that chooses its
! helicities as a MadMatrix library does: from the first nlearn events it is
! called with. It has two helicities. The second vanishes in the soft limit,
! and is as large as the first at an ordinary point.
module library_fixture
  use fks_phase_space_data, only: p_born, xi_ev => xi_i_fks_ev, &
       y_ev => y_ij_fks_ev, p1_cnt, jac_cnt, xi_cnt => xi_i_fks_cnt
  implicit none
  integer, parameter :: nexternal=5, namp=3
  real(8) :: amp_split(namp)
  common /test_amp_split/ amp_split
  logical :: softtest, colltest
  common /sctests/ softtest, colltest
  real(8) :: xi_fix, y_fix
  common /cxiyfix/ xi_fix, y_fix
  integer :: nlearn=0, ndraws=0, nfull=0, nlost=0
  ! the events seen by the real (1) and by the Born (2), the different points
  ! among the first nlearn of them, and the choice of the real
  integer :: nevents(2)=0, ndifferent(2)=0
  real(8) :: seen(100,2)=-1d0
  logical :: keep_second=.false.
contains
  subroutine count_event(which,point)
    integer, intent(in) :: which
    real(8), intent(in) :: point
    nevents(which)=nevents(which)+1
    if (nevents(which).gt.nlearn) return
    if (.not.any(seen(:,which).eq.point)) ndifferent(which)=ndifferent(which)+1
    seen(nevents(which),which)=point
  end subroutine count_event
end module library_fixture

module fks_phase_space
  implicit none
  private
  public :: generate_momenta
contains
subroutine generate_momenta(ndim,iconfig,wgt,x,p,p_lab,p_cms)
  use library_fixture
  implicit none
  integer :: ndim, iconfig
  real(8) :: wgt, x(99), p(0:3,nexternal), p_lab(0:3,nexternal), p_cms(0:3,nexternal)
  if (any(x(1:ndim).lt.0d0).or.any(x(1:ndim).ge.1d0)) error stop 'x outside [0,1]'
  wgt=1d0
  jac_cnt=1d0
  p=0d0
  p_lab=0d0
  p_cms=0d0
  p1_cnt=0d0
  p_born=0d0
  ! one point in four is outside of the phase space
  if (x(1).lt.0.25d0) then
    wgt=-1d0
    return
  endif
  p(0,1)=x(1)
  p_born(0,1)=x(1)
  xi_ev=x(ndim-2)**2
  y_ev=1d0-2d0*x(ndim-1)**2
  if (softtest) xi_ev=xi_fix
  if (colltest) y_ev=y_fix
  xi_cnt=xi_ev
end subroutine generate_momenta
end module fks_phase_space

subroutine sborn_frame(p,born)
  use library_fixture
  implicit none
  real(8) :: p(0:3,nexternal-1), born(2)
  born=1d0
  call count_event(2,p(0,1))
end subroutine sborn_frame

! The full real, or the limit with the Born
subroutine sreal(p,xi,y,wgt)
  use library_fixture
  implicit none
  real(8) :: p(0:3,nexternal), xi, y, wgt, second
  wgt=0d0
  amp_split=0d0
  if (xi.eq.0d0.or.y.eq.1d0) then
    call count_event(2,p1_cnt(0,1,0))
    return
  endif
  call count_event(1,p(0,1))
  second=xi**4
  if (nevents(1).le.nlearn.and.second.gt.1d-3) keep_second=.true.
  if (second.gt.1d-3) then
    nfull=nfull+1
    if (.not.keep_second) nlost=nlost+1
  endif
end subroutine sreal

subroutine set_cms_stuff(icount)
  integer :: icount
end subroutine set_cms_stuff

real(8) function ran2()
  use library_fixture, only: ndraws
  implicit none
  integer(8), save :: state=4711
  ndraws=ndraws+1
  state=mod(state*48271_8,2147483647_8)
  ran2=dble(state)/2147483647d0
end function ran2

! What the driver needs of the output and of the cards: one FKS configuration
! with one Born graph, 100 soft and 100 collinear tests of ten steps.
subroutine read_input_file(ilim,nsoft,ncoll,first,last,xi_input,y_input)
  implicit none
  integer :: ilim, nsoft, ncoll, first, last
  real(8) :: xi_input, y_input
  ilim=2
  nsoft=100
  ncoll=100
  first=1
  last=1
  xi_input=-2d0
  y_input=-2d0
end subroutine read_input_file

subroutine init_test_limits(ilim,nstep)
  use library_fixture, only: nlearn
  implicit none
  integer :: ilim, nstep
  character(16) :: argument
  call get_command_argument(1,argument)
  read(argument,*) nlearn
  nstep=10
end subroutine init_test_limits

subroutine init_new_loop(fks_loop,first,last,mass)
  implicit none
  integer :: fks_loop, first, last
  real(8) :: mass
  first=1
  last=1
  mass=0d0
end subroutine init_new_loop

subroutine init_iconfig_loop(ilim)
  implicit none
  integer :: ilim
end subroutine init_iconfig_loop

subroutine check_limit_and_print_result()
end subroutine check_limit_and_print_result

subroutine print_summary(iconfig,ntests)
  use library_fixture, only: colltest, ndraws, ndifferent, nevents, nfull, nlost, softtest
  implicit none
  integer :: iconfig, ntests
  if (softtest) return
  if (.not.colltest) error stop 'neither a soft nor a collinear test'
  print '(a,6i6)', 'RESULT', ndifferent, ndraws, nevents(1), nfull, nlost
end subroutine print_summary

! Of the test of the MC counterterms (ilim=1), not run here
subroutine compute_MC_subt_term_test()
  error stop 'compute_MC_subt_term_test'
end subroutine compute_MC_subt_term_test

subroutine fks_inc_chooser()
  error stop 'fks_inc_chooser'
end subroutine fks_inc_chooser

subroutine update_coltype_and_charge()
  error stop 'update_coltype_and_charge'
end subroutine update_coltype_and_charge

real(8) function fks_Sij()
  error stop 'fks_Sij'
  fks_Sij=0d0
end function fks_Sij
