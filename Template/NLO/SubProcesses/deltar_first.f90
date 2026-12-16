! Continuous, globally ordered first emission. Each Poisson site proposes
! one common point in the radiation cube. Its marks (sectors and real
! flavours) are mutually exclusive, with different possible ordering scales.
! No knowledge of a PDF library, FKS implementation or shower is needed.
module deltar_first
  use iso_fortran_env, only: dp => real64
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  implicit none
  private
  public :: proposal, compete, split_real, combine_first, resolution, survival_above

  type proposal
     real(dp) :: length = 0, coefficient = 0
     ! Optional asymmetric ISR map and the endpoints of the FKS charts.
     real(dp) :: beam_log = 0, xi_min = 0, angle_min = 0
     real(dp) :: beam_band = 0
     real(dp) :: mass_angle = 0
   contains
     procedure :: density
     procedure :: draw
  end type
contains
  ! u,v are the generator's radiation random numbers before the FKS map.
  ! On the triangle 2 log(1/u) + log(1/v) < L the density is c/(u v)
  ! per du dv dphi (phi uniform on [0,1]). Its integral is c L^2 / 4.
  ! The backward g -> gg kernel also has a small-z pole. In the
  ! asymmetric chart dz/z = -beam_log dx. Add sites flat in x (not
  ! log x), restricted smoothly to the low transverse scales where the
  ! running PDF ratio can be large. This changes the proposal, and the
  ! screen only where it was active. Both X and Y use the same g.
  pure function collinear_band(self, x, y) result(weight)
    class(proposal), intent(in) :: self
    real(dp), intent(in) :: x, y
    real(dp) :: weight
    weight = 1/(1+y*(2*sinh(0.5_dp*self%beam_log*x)/self%beam_band)**2)
  end function

  pure function density(self, z) result(g)
    class(proposal), intent(in) :: self
    real(dp), intent(in) :: z(3)
    real(dp) :: g, x, y
    g = 0
    if (self%coefficient == 0) return
    if (self%beam_log <= 0) then
       if (z(1)**2*z(2) > exp(-self%length)) g = self%coefficient/(z(1)*z(2))
       return
    end if
    ! The actual charts regulate x = u^2 and y = (1-cos theta)/2.
    ! In the ISR chart 1-xi = exp(-ell*x) and kT/sqrt(s_B) is
    ! 2 sinh(ell*x/2) sqrt(y(1-y)). For massless FSR the Durham
    ! distance in the Born frame is bounded above by sqrt(s_B)*x*sqrt(y).
    ! Outside the proposal, any resolved real is kept in the complement.
    x = self%xi_min + (1-self%xi_min)*z(1)**2
    y = self%angle_min + (1-self%angle_min)*z(2)**2
    if (self%mass_angle > 0) then
       ! For a massive FKS sister q is nonzero at y=0. On the first
       ! branch xi <= x/rat_xi**2 <= 4 x as rat_xi >= 1/2. On the
       ! second branch u >= 1/2 and xi <= 1. In both cases q <= xi Q.
       if (4*x <= exp(-self%length)) return
    else
       if (max(x,2*sinh(0.5_dp*self%beam_log*x))*sqrt(y) <= exp(-self%length)) return
    end if
    g = self%coefficient*((1-self%xi_min)*z(1)/x)*((1-self%angle_min)*z(2)/(y+self%mass_angle))
    if (self%beam_band > 0) g = g*(1+self%beam_log*x*collinear_band(self,x,y))
  end function

  subroutine draw(self, uniform, z, n)
    class(proposal), intent(in) :: self
    real(dp), external :: uniform
    real(dp), intent(out) :: z(:,:)
    integer, intent(out) :: n
    real(dp) :: remaining, l, x, y, site(3), ylo
    integer :: channel
    n = 0
    if (self%beam_log > 0) then
       if (.not.(self%xi_min > 0.and.self%xi_min < 1.and.self%angle_min > 0.and.self%angle_min < 1)) &
            error stop 'DeltaR: invalid radiation chart endpoints'
       ! Start with the whole regulated log rectangle and thin cheaply,
       ! before any map, matrix element or PDF needs to be evaluated.
       ! The massive-leg proposal is logarithmic in y + m^2/(4 E^2).
       ! This regularizes only the sampling density, never the matrix element.
       ylo = (self%angle_min+self%mass_angle)/(1+self%mass_angle)
       do channel = 1,merge(2,1,self%beam_band > 0)
          remaining = -self%coefficient*log(ylo)/4
          if (channel == 1) then
             remaining = -remaining*log(self%xi_min)
          else
             remaining = remaining*self%beam_log*(1-self%xi_min)
          end if
          do while (remaining > 0)
             remaining = remaining + log(uniform())
             if (remaining <= 0) exit
             if (channel == 1) then
                x = self%xi_min**uniform()
             else
                x = self%xi_min+(1-self%xi_min)*uniform()
             end if
             y = (1+self%mass_angle)*ylo**uniform()-self%mass_angle
             if (channel == 2) then
                if (uniform() > collinear_band(self,x,y)) cycle
             end if
             site(1) = sqrt(max(0._dp,(x-self%xi_min)/(1-self%xi_min)))
             site(2) = sqrt(max(0._dp,(y-self%angle_min)/(1-self%angle_min)))
             site(3) = 0
             if (self%density(site) <= 0) cycle
             n = n+1
             if (n > size(z,2)) error stop 'DeltaR: Poisson list exceeds available folds'
             site(3) = uniform()
             z(:,n) = site
          end do
       end do
       return
    end if
    remaining = self%coefficient*self%length**2/4
    do while (remaining > 0)
       remaining = remaining + log(uniform())
       if (remaining <= 0) exit
       n = n+1
       ! Never truncate a Poisson tail or silently reject a busy point.
       if (n > size(z,2)) error stop 'DeltaR: Poisson list exceeds available folds'
       l = self%length*sqrt(uniform())
       z(1,n) = exp(-0.5_dp*l*uniform())
       z(2,n) = exp(-l)/z(1,n)**2
       z(3,n) = uniform()
       if (self%density(z(:,n)) <= 0) error stop 'DeltaR: emission proposal outside its support'
    end do
  end subroutine

  ! Beam kT for initial-state radiation and the Durham scale for FSR.
  ! With a massive daughter the four-vector dot product keeps a finite
  ! mass term, including for a vanishing three-momentum.
  pure function resolution(p, i, j) result(q)
    real(dp), intent(in) :: p(0:,:)
    integer, intent(in) :: i, j
    real(dp) :: q, ei, ej, angle
    q = norm2(p(1:2,i))
    if (j <= 2) return
    ei = p(0,i)
    ej = p(0,j)
    q = 0
    if (min(ei,ej) <= 0) return
    angle = 1-dot_product(p(1:3,i),p(1:3,j))/(ei*ej)
    q = min(ei,ej)*sqrt(max(0._dp, 2*angle))
  end function

  ! Partition the real measure into a singular part and a complementary
  ! hard sample. Return proposed intensities in units of the Born times g.
  ! Rows of a site must be screened TOGETHER for each underlying flavour.
  ! Input weights include the radiation Jacobian. Kernel 0 follows R
  ! in singular limits. Kernels 1 and 2 start from the positive native
  ! counterterm, retaining its dead zones. Kernel 2 removes the upper
  ! bound on M/R to diagnose oversubtraction and large signed weights.
  ! The running factor always enters the hazard. Optionally leave the
  ! hard difference at its native fixed-order scales.
  subroutine split_real(born, real_w, mc, q, q0, hard, ratio, running, g, prob, target, remnant, kernel, run_hard)
    real(dp), intent(in) :: born, real_w(:), mc(:), q(:), q0, hard, ratio, running(:), g
    real(dp), intent(out) :: prob(:), target(:), remnant(:)
    integer, intent(in), optional :: kernel
    logical, intent(in), optional :: run_hard
    real(dp) :: mass, scale, profile, m, native, subtraction(size(q))
    integer :: i, choice
    logical :: dress
    choice = 0
    if (present(kernel)) choice = kernel
    dress = .true.
    if (present(run_hard)) dress = run_hard
    if (choice < 0.or.choice > 2) error stop 'DeltaR: invalid first-emission kernel'
    subtraction = 0
    prob = 0
    target = 0
    remnant = real_w
    if (born <= 0) return
    ! Project unresolved radiation on a passing Born. A failed Born cut
    ! has no such projection and keeps the whole real, including below q0.
    where (q <= q0) remnant = 0
    if (g <= 0) return
    do i = 1,size(q)
       if (real_w(i) <= 0 .or. q(i) <= q0) cycle
       if (.not.(running(i) > 0.and.ieee_is_finite(running(i)))) error stop 'DeltaR: invalid evolution factor'
       if (choice == 0) then
          profile = 1/(1+(q(i)/hard)**2)
          native = min(1._dp, sqrt(q(i)/hard))
          m = real_w(i) + native*(min(ratio*real_w(i),max(mc(i),real_w(i)/ratio))-real_w(i))
          target(i) = profile*real_w(i)
          subtraction(i) = profile*m
       else
          ! Include G-replacement lines in mc. A signed or inaccessible
          ! history has no positive hazard and stays entirely in F.
          m = max(0._dp,mc(i))
          if (choice == 1) m = min(m,ratio*real_w(i))
          target(i) = min(real_w(i),ratio*m)
          subtraction(i) = m
       end if
       prob(i) = subtraction(i)*running(i)
    end do
    mass = sum(prob)
    if (mass == 0) return
    scale = min(1._dp, born*g/mass)
    remnant = remnant-scale*target
    prob = prob/max(mass,born*g)
    if (dress) then
       target = target*running/max(mass,born*g)
    else
       ! target - prob = d (R_s - M)/(b g), while prob = d L M/(b g).
       ! Evaluating the difference before dividing avoids loss of
       ! precision in the soft limit and makes R_s = M an exact null.
       target = prob + (target-subtraction)/max(mass,born*g)
    end if
  end subroutine

  ! An independent X point has no self-site to exclude. Veto every
  ! strictly harder mark, summing within each mutually exclusive site.
  pure function survival_above(cut, q, k) result(probability)
    real(dp), intent(in) :: cut, q(:,:), k(:,:)
    real(dp) :: probability, total
    integer :: p
    probability = 1
    do p = 1,size(k,2)
       total = sum(k(:,p),mask=q(:,p)>cut)
       probability = probability*max(0._dp,1-total)
    end do
  end function

  ! Conditional survival against every OTHER site in the same list.
  ! Summing mutually exclusive marks precedes multiplying independent
  ! sites. For equal scales the smaller site index wins deterministically.
  subroutine compete(q, k, survive, empty)
    real(dp), intent(in) :: q(:,:), k(:,:)
    real(dp), intent(out) :: survive(:,:), empty
    integer :: a, p, i, j, n
    real(dp) :: veto, remaining(size(k,2)), error
    n = size(k,2)
    if (any(k < 0).or..not.all(ieee_is_finite(k))) error stop 'DeltaR: invalid proposal probability'
    remaining = 1-sum(k,dim=1)
    if (any(remaining < -1.e-12_dp)) error stop 'DeltaR: invalid total rate at a Poisson site'
    empty = product(max(0._dp,remaining))
    survive = 0
    do p = 1,n
       do i = 1,size(k,1)
          if (k(i,p) == 0) cycle
          remaining = 1
          do a = 1,n
             if (a == p) cycle
             veto = 0
             do j = 1,size(k,1)
                if (q(j,a) > q(i,p).or.(q(j,a) == q(i,p).and.a < p)) veto = veto+k(j,a)
             end do
             remaining(a) = max(0._dp,1-veto)
          end do
          survive(i,p) = product(remaining)
       end do
    end do
    error = empty + sum(survive*k) - 1
    if (.not.ieee_is_finite(error).or.abs(error) > 1.e-10_dp) error stop 'DeltaR: first-step unitarity'
  end subroutine

  ! Given TWO independent lists at one Born, use the complementary
  ! hard integral of one as the debit in the S weight of the other.
  ! Input k = K/g, target - k = H*/(Pi b g), base = NLO_X - (F1+F2)/2.
  ! With a Sudakov-weighted complement, half_diff = (F1-F2)/2
  ! makes the base for list l use ONLY the opposite list for F.
  ! The only output measures are W and W0 (plus the mean F at the caller).
  subroutine combine_first(born, base, last, q, k, target, w, w0, h, empty, debit, half_diff)
    real(dp), intent(in) :: born, base, q(:,:), k(:,:), target(:,:)
    integer, intent(in) :: last(0:2)
    real(dp), intent(out) :: w(:,:), w0, h(:,:), empty(2), debit(2)
    real(dp), intent(in), optional :: half_diff
    real(dp) :: survival(size(k,1),size(k,2)), a, norm, delta
    integer :: l, i, j
    if (last(0) /= 0.or.last(1) < 0.or.last(1) > last(2).or.last(2) /= size(k,2)) &
         error stop 'DeltaR: invalid first-emission list sizes'
    do l = 1,2
       i = last(l-1)+1
       j = last(l)
       call compete(q(:,i:j), k(:,i:j), survival(:,i:j), empty(l))
       h(:,i:j) = born*survival(:,i:j)*(target(:,i:j)-k(:,i:j))
       debit(l) = sum(h(:,i:j))
    end do
    w0 = 0
    delta = 0
    if (present(half_diff)) delta = half_diff
    do l = 1,2
       i = last(l-1)+1
       j = last(l)
       a = base-debit(3-l)+merge(delta,-delta,l==1)
       ! H + first S emission, added at identical kinematics BEFORE abs.
       w(:,i:j) = 0.5_dp*(h(:,i:j)+survival(:,i:j)*k(:,i:j)*a)
       w0 = w0+0.5_dp*empty(l)*a
    end do
    norm = max(abs(born),abs(base),abs(delta),sum(abs(h)),tiny(1._dp))
    if (.not.ieee_is_finite(w0).or..not.all(ieee_is_finite(w)).or. &
        abs(w0+sum(w)-base) > 1.e-10_dp*norm) error stop 'DeltaR: first-emission sum rule'
  end subroutine
end module
