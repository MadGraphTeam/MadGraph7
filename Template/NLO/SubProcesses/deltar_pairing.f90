! Signed cancellations at a single MINT point. No shower or process data here.
! A mark selects a subset of the *product* of the original H,S measure
! and a unit-normalized auxiliary shower. It never replaces the MC term.
module deltar_pairing
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use iso_fortran_env, only: dp => real64
  implicit none
  private
  public :: redistribute, resolution, damping_factor, guard_trial
contains

  ! Both profiles vanish linearly in each unresolved limit. The symmetric
  ! one uses the mean of the two scales instead of the larger scale.
  function damping_factor(kt,start,profile) result(factor)
    real(dp), intent(in) :: kt,start
    integer, intent(in) :: profile
    real(dp) :: factor
    factor = min(1._dp,kt/start)
    select case (profile)
    case (0)
    case (1)
       factor = 2*factor/(1+factor)
    case default
       error stop 'DeltaR: unknown damping profile'
    end select
  end function

  ! A forced threshold splitting can survive the weak-coupling limit.
  ! Count sub-threshold trials as unmarked, keeping the original number of
  ! draws and allocation. Changing the S start can also alter a forced step.
  subroutine guard_trial(pt,forced_pt_max,cap)
    real(dp), intent(inout) :: pt(:),cap
    real(dp), intent(in) :: forced_pt_max
    if (.not.ieee_is_finite(forced_pt_max).or.forced_pt_max<0) &
       error stop 'DeltaR: invalid forced-branching bound'
    if (forced_pt_max>0) then
       where (pt>=0.and.pt<=forced_pt_max) pt=0
       cap=0
    end if
  end subroutine

  ! Use the stored H momenta. The beam pT is invariant under ISR boosts.
  ! The Durham distance uses the frame supplied by the caller.
  ! For a final-state sister also bound by the Durham relative kT.
  pure function resolution(p, i, j) result(q)
    real(dp), intent(in) :: p(0:,:)
    integer, intent(in) :: i,j
    real(dp) :: q, dot, pi, pj
    q = norm2(p(1:2,i))
    if (j <= 2) return
    pi = norm2(p(1:3,i))
    pj = norm2(p(1:3,j))
    if (min(pi,pj) <= 0) then
       q = 0
       return
    end if
    dot = dot_product(p(1:3,i),p(1:3,j))/(pi*pj)
    q = min(q, min(pi,pj)*sqrt(max(0._dp,2*(1-dot))))
  end function

  ! h(:) are disjoint hard owners of the same underlying flavour.
  ! Split the available S magnitude proportionally among opposite signs
  ! BEFORE marking. This bounds the transfer by |H| times an emission
  ! probability, even where the positive S weight is very large.
  subroutine redistribute(s,h,q,pt,strength,cap,uniform,ceiling,overlap,moved,damping)
    real(dp), intent(inout) :: s,h(:)
    real(dp), intent(in) :: q(:),pt(:),strength,cap,uniform
    real(dp), intent(in), optional :: damping(:)
    real(dp), intent(out) :: ceiling,overlap,moved
    real(dp) :: total,remaining,p,amount,allocated_h,cut,sgn
    real(dp) :: capped(size(h))
    integer :: i

    if (size(h)/=size(q) .or. size(pt)==0) error stop 'DeltaR: invalid sample dimensions'
    if (present(damping)) then
       if (size(damping)/=size(h) .or. .not.all(damping>=0.and.damping<=1)) &
            error stop 'DeltaR: invalid damping'
    end if
    if (.not.all(ieee_is_finite(pt)) .or. any(pt<0)) error stop 'DeltaR: invalid trial'
    if (.not.all(ieee_is_finite(q)) .or. any(q<=0)) error stop 'DeltaR: invalid resolution'
    if (.not.all([strength,cap,uniform]>=0 .and. [strength,cap,uniform]<=1)) &
         error stop 'DeltaR: invalid control'
    ceiling = 0
    moved = 0
    sgn = sign(1._dp,s)
    total = sum(abs(h), mask=sgn*h<0)
    overlap = min(total,abs(s))
    if (overlap==0 .or. (strength==0 .and. cap==0)) return
    capped = 0
    do i=1,size(h)
       if (sgn*h(i)>=0) cycle
       allocated_h = abs(h(i))*(overlap/total)
       ! Never renormalize the remaining shares. A singular partner
       ! must retain its power suppression even when it is the only one.
       if (present(damping)) allocated_h = allocated_h*damping(i)
       p = real(count(pt>q(i)),dp)/size(pt)
       amount = allocated_h*strength*p
       h(i) = h(i)+sgn*amount
       moved = moved+amount
       ! The two controls act on complementary subsets. For arbitrary
       ! strengths, strength*p + cap*(1-p) <= 1, so the capped weight
       ! always fits inside the residual even with the transfer off.
       capped(i) = cap*allocated_h*(1-p)
    end do
    ! The capped and ordinary pieces always have the same sign. Drawing
    ! their relative share can therefore be postponed until unweighting.
    remaining = max(0._dp,abs(s)-moved)
    s = sgn*remaining
    if (remaining==0 .or. cap==0) return
    cut = uniform*remaining
    do i=1,size(h)
       if (cut<capped(i)) then
          ceiling = q(i)
          return
       end if
       cut = cut-capped(i)
    end do
  end subroutine
end module deltar_pairing
