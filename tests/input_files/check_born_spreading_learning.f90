! MINT step 0 learns a Born-spreading table from its own points.
!
! The integrand mimics an S event at Born variable x(1): with u=x(2)**2 and
! v=x(3)**2 (the Born radiation measure is du dv = 4 x(2) x(3) dx(2) dx(3)),
!    S = B f(u,v) + c(u),   B = 1+x(1),
!    c = B (-3 for u < 1/4, 1/2 otherwise),
! in that measure. With f=1 a quarter of the radiation phase space is negative
! (negative mass B/2). Moving three quarters of the Born to u < 1/4 cancels it
! completely. Any normalized f leaves the integral, 5/8 int B = 15/16, intact.
module learning_case
  implicit none
  integer :: observed=0
contains
  double precision function radiation_rest(u)
    double precision, intent(in) :: u
    if (u.lt.0.25d0) then
       radiation_rest=-3d0
    else
       radiation_rest=0.5d0
    endif
  end function radiation_rest
end module learning_case

program check_learning
  use mint_module
  use learning_case
  implicit none
  double precision, external :: integrand
  double precision, parameter :: expected=15d0/16d0
  integer, parameter :: nq=400
  integer :: i,j
  double precision :: u,v,f,neg_unit,neg_table,norm
  character(len=16) :: arg

  nchans=1
  iconfigs(1)=1
  ndim=4
  ncalls0=-1
  itmax=12
  imode=0
  n_ord_virt=0
  ifold=1
  accuracy=0.01d0
  min_virt_fraction_mint=0.01d0
  wgt_mult=1d0
  fixed_order=.false.
  nlo_ps=.true.
  only_virt=.false.
  call get_command_argument(1,arg)
  call born_spread_configure(trim(arg).ne.'off',5,2,1,ndim)
  call mint(integrand)
  if (abs(ans(2,0)-expected).gt.max(4d0*unc(2,0),1d-3*expected)) then
     write(*,*) 'FAIL spreading changed the integral',ans(2,0),unc(2,0),expected
     stop 1
  endif
  if (trim(arg).eq.'off') then
     write(*,*) 'PASS unspread integral',ans(2,0),unc(2,0)
     stop
  endif
  if (observed.eq.0.or.born_spread_learning.or..not.born_spread_ready) stop 2
  ! The written table is the one that is applied in later steps.
  call born_spread_configure(.true.,5,2,1,ndim)
  call born_spread_load_table
  if (abs(born_spread_normalization(1)-1d0).gt.1d-10) stop 3
  ! Midpoint quadrature of the negative mass per unit Born, in (u,v).
  neg_unit=0d0
  neg_table=0d0
  norm=0d0
  do i=1,nq
     u=(i-0.5d0)/nq
     do j=1,nq
        v=(j-0.5d0)/nq
        call born_spread_set_point(1,u,v)
        call born_spread_set_sector(1,1)
        f=born_spread_factor(1)
        norm=norm+f/nq**2
        neg_unit=neg_unit+max(0d0,-(1d0+radiation_rest(u)))/nq**2
        neg_table=neg_table+max(0d0,-(f+radiation_rest(u)))/nq**2
     enddo
  enddo
  if (abs(norm-1d0).gt.1d-2) stop 4
  if (abs(neg_unit-0.5d0).gt.1d-12) stop 5
  if (neg_table.gt.0.05d0*neg_unit) then
     write(*,*) 'FAIL learned table keeps negative mass',neg_table,neg_unit
     stop 6
  endif
  write(*,*) 'PASS MINT0 learning',ans(2,0),unc(2,0),neg_table/neg_unit
end program check_learning

double precision function integrand(x,vol,ifl,weights)
  use mint_module, only: ndimmax,nintegrals,pass_cuts_check,born_spread_set_point, &
       born_spread_set_sector,born_spread_factor,born_spread_observe, &
       born_spread_applied_b,born_spread_applied_sv,born_spread_active
  use learning_case
  implicit none
  double precision :: x(ndimmax),vol,weights(nintegrals)
  integer :: ifl
  double precision :: u,v,born,measure,f,b(1),s(1),c(1),total
  u=x(2)**2
  v=x(3)**2
  measure=4d0*x(2)*x(3)
  born=(1d0+x(1))*measure*vol
  f=1d0
  if (born_spread_active) then
     call born_spread_set_point(1,u,v)
     call born_spread_set_sector(1,1)
     f=born_spread_factor(1)
     born_spread_applied_b(1)=f
     born_spread_applied_sv(1)=1d0
  endif
  b(1)=born*f
  s(1)=0d0
  c(1)=(1d0+x(1))*radiation_rest(u)*measure*vol
  ! As in the driver, the closing call of a point records its S event.
  if (born_spread_active.and.ifl.eq.2) then
     call born_spread_observe(1,b,s,c,1)
     observed=observed+1
  endif
  total=b(1)+c(1)
  weights=0d0
  weights(1)=abs(total)
  weights(2)=total
  pass_cuts_check=.true.
  integrand=weights(1)
end function integrand

double precision function ran2()
  ! Deterministic Park-Miller generator; use wide integers for the product.
  implicit none
  integer, parameter :: wide=selected_int_kind(18)
  integer(kind=wide), save :: seed=12345
  seed=mod(16807_wide*seed,2147483647_wide)
  ran2=dble(seed)/2147483647d0
end function ran2
